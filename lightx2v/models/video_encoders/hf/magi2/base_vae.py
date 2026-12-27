# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 decoder using the shared Turbo-VAED network and window layout."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from lightx2v.models.video_encoders.hf.wan.vae import RMS_norm as ChannelNorm
from lightx2v.models.video_encoders.hf.wan.vae_2_2 import RMS_norm, Wan2_2_VAE

from .turbo_vae import Magi2TurboVAE


def video_pixels(video):
    """Convert [1, 3, T, H, W] to host THWC, truncating as in MAGI-2."""
    chunks = []
    for chunk in video[0].split(16, dim=1):
        values = (chunk.float() * 0.5 + 0.5).clamp_(0, 1).mul_(255)
        chunks.append(values.permute(1, 2, 3, 0).to(torch.uint8).cpu())
    return torch.cat(chunks)


class BaseWanVAE(Wan2_2_VAE):
    def __init__(self, vae_path, device, cpu_offload):
        # Offload by stage so a group of reference clips only moves the encoder once.
        super().__init__(vae_path=vae_path, device="cpu" if cpu_offload else device)
        self.scale = [tensor.to(device) for tensor in self.scale]
        self.encoder = torch.nn.ModuleList([self.model.encoder, self.model.conv1])
        self.decoder = torch.nn.ModuleList([self.model.conv2, self.model.decoder])
        # MAGI-2 uses Wan's L2 channel normalization instead of the Wan2.2 mean-square epsilon.
        for name, layer in list(self.model.named_modules()):
            if isinstance(layer, RMS_norm):
                norm = ChannelNorm(layer.gamma.size(0), images=layer.gamma.ndim == 3)
                norm.gamma = layer.gamma
                self.model.set_submodule(name, norm.eval())


class BaseTurboVAE(Magi2TurboVAE):
    def __init__(self, path, device):
        path = Path(path)
        super().__init__(arch_config=json.loads((path / "config.json").read_text()), device=device)
        self.load_state_dict(load_file(path / "model.safetensors"), assign=True)
        self.decoder.to(torch.bfloat16)
        self.eval().requires_grad_(False)

    def decode(self, video):
        # Round the latent before applying Wan's inverse standard deviation.
        z = video[None].bfloat16() / self.latents_std.reciprocal() + self.latents_mean
        z, _ = self._pad_to_window_grid(z.bfloat16())
        frames = []
        for start, stop, first, left, right in self._window_specs(z.size(2)):
            output = self.decoder(z[:, :, start:stop], is_first_chunk=first)
            frames.append(video_pixels(output[:, :, left:right]))
        count = 1 + (video.size(1) - 1) * self.temporal_compression_ratio
        return torch.cat(frames)[:count]
