# SPDX-License-Identifier: MIT
# Adapted from hzwer/Practical-RIFE, RIFEv4.26_0921/IFNet_HDv3.py and model/warplayer.py.
# https://github.com/hzwer/Practical-RIFE
#
# MIT License
#
# Copyright (c) 2021 hzwer
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""RIFE v4.26 midpoint interpolation for MAGI-2."""

import torch
import torch.nn.functional as F
from torch import nn


class _Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn0 = nn.Conv2d(3, 16, 3, stride=2, padding=1)
        self.cnn1 = nn.Conv2d(16, 16, 3, padding=1)
        self.cnn2 = nn.Conv2d(16, 16, 3, padding=1)
        self.cnn3 = nn.ConvTranspose2d(16, 4, 4, stride=2, padding=1)

    def forward(self, x):
        for conv in (self.cnn0, self.cnn1, self.cnn2):
            x = F.leaky_relu(conv(x), 0.2, inplace=True)
        return self.cnn3(x)


class _ResConv(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.beta = nn.Parameter(torch.ones(1, channels, 1, 1))

    def forward(self, x):
        return F.leaky_relu(self.conv(x) * self.beta + x, 0.2, inplace=True)


class _IFBlock(nn.Module):
    def __init__(self, inputs, channels):
        super().__init__()
        self.conv0 = nn.Sequential(
            nn.Sequential(nn.Conv2d(inputs, channels // 2, 3, stride=2, padding=1), nn.LeakyReLU(0.2, inplace=True)),
            nn.Sequential(nn.Conv2d(channels // 2, channels, 3, stride=2, padding=1), nn.LeakyReLU(0.2, inplace=True)),
        )
        self.convblock = nn.Sequential(*(_ResConv(channels) for _ in range(8)))
        self.lastconv = nn.Sequential(nn.ConvTranspose2d(channels, 13 * 4, 4, stride=2, padding=1), nn.PixelShuffle(2))

    def forward(self, x, scale, flow=None):
        if scale != 1:
            x = F.interpolate(x, scale_factor=1 / scale, mode="bilinear", align_corners=False)
        if flow is not None:
            if scale != 1:
                flow = F.interpolate(flow, scale_factor=1 / scale, mode="bilinear", align_corners=False) / scale
            x = torch.cat((x, flow), dim=1)
        out = self.lastconv(self.convblock(self.conv0(x)))
        if scale != 1:
            out = F.interpolate(out, scale_factor=scale, mode="bilinear", align_corners=False)
        delta, mask, features = out.split((4, 1, 8), dim=1)
        return delta * scale, mask, features


def _warp(x, flow, grid):
    height, width = x.shape[-2:]
    offset = torch.stack((flow[:, 0] / ((width - 1) / 2), flow[:, 1] / ((height - 1) / 2)), dim=-1)
    return F.grid_sample(x, grid + offset, mode="bilinear", padding_mode="border", align_corners=True)


class _RIFE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = _Encoder()
        self.block0 = _IFBlock(15, 192)
        self.block1 = _IFBlock(28, 128)
        self.block2 = _IFBlock(28, 96)
        self.block3 = _IFBlock(28, 64)
        self.block4 = _IFBlock(28, 32)

    @torch.no_grad()
    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        """Interpolate two FP32 RGB batches [B, 3, H, W] in [0, 1] at t=0.5."""
        height, width = left.shape[-2:]
        # The coarsest level downsamples 16x before two stride-2 convolutions.
        if height % 64 or width % 64:
            padding = (0, -width % 64, 0, -height % 64)
            left, right = F.pad(left, padding), F.pad(right, padding)

        y, x = torch.meshgrid(
            torch.linspace(-1, 1, left.shape[2], device=left.device, dtype=torch.float32),
            torch.linspace(-1, 1, left.shape[3], device=left.device, dtype=torch.float32),
            indexing="ij",
        )
        grid = torch.stack((x, y), dim=-1)
        timestep = torch.full_like(left[:, :1], 0.5)
        f0, f1 = self.encode(left), self.encode(right)
        flow, mask, features = self.block0(torch.cat((left, right, f0, f1, timestep), dim=1), 16)

        # Warp RGB and encoder features with the same sampling grid, keeping checkpoint channel order.
        source0 = torch.cat((left, f0), dim=1)
        source1 = torch.cat((right, f1), dim=1)
        for block, scale in ((self.block1, 8), (self.block2, 4), (self.block3, 2), (self.block4, 1)):
            warped0 = _warp(source0, flow[:, :2], grid)
            warped1 = _warp(source1, flow[:, 2:], grid)
            inputs = torch.cat((warped0[:, :3], warped1[:, :3], warped0[:, 3:], warped1[:, 3:], timestep, mask, features), dim=1)
            delta, mask, features = block(inputs, scale, flow)
            flow = flow + delta

        weight = mask.sigmoid()
        output = _warp(left, flow[:, :2], grid) * weight + _warp(right, flow[:, 2:], grid) * (1 - weight)
        return output[:, :, :height, :width].clamp_(0, 1)


def load_rife(path: str, device: torch.device) -> nn.Module:
    """Load official RIFE v4.26 flownet.pkl weights for midpoint inference."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = {key.removeprefix("module."): value for key, value in state.items()}
    weights = {key: value for key, value in state.items() if not key.startswith(("teacher.", "caltime."))}
    with torch.device("meta"):
        model = _RIFE()
    model.load_state_dict(weights, strict=True, assign=True)
    return model.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
