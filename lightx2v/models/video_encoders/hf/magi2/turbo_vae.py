# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 distilled TurboVAE decoder (with multi-GPU parallel windowing) & Wan2.2 VAE wrapper."""

from __future__ import annotations

import json
import os
import pickle
import zipfile

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from einops import rearrange
from loguru import logger
from safetensors.torch import load_file
from torch import nn

from lightx2v.common.offload.module_adapter import temporary_device_weights
from lightx2v.models.networks.magi2.vae_quant import restore_vae_weights
from lightx2v.models.video_encoders.hf.wan.vae_2_2 import Wan2_2_VAE, convert_to_channels_last_3d, get_wan22_vae_scale
from lightx2v.utils.envs import GET_USE_CHANNELS_LAST_3D
from lightx2v.utils.registry_factory import COMPILE_BACKEND_REGISTER
from lightx2v_platform.base.global_var import AI_DEVICE

torch_device_module = getattr(torch, AI_DEVICE)

LATENTS_MEAN: tuple[float, ...] = (
    -0.2289,
    -0.0052,
    -0.1323,
    -0.2339,
    -0.2799,
    0.0174,
    0.1838,
    0.1557,
    -0.1382,
    0.0542,
    0.2813,
    0.0891,
    0.1570,
    -0.0098,
    0.0375,
    -0.1825,
    -0.2246,
    -0.1207,
    -0.0698,
    0.5109,
    0.2665,
    -0.2108,
    -0.2158,
    0.2502,
    -0.2055,
    -0.0322,
    0.1109,
    0.1567,
    -0.0729,
    0.0899,
    -0.2799,
    -0.1230,
    -0.0313,
    -0.1649,
    0.0117,
    0.0723,
    -0.2839,
    -0.2083,
    -0.0520,
    0.3748,
    0.0152,
    0.1957,
    0.1433,
    -0.2944,
    0.3573,
    -0.0548,
    -0.1681,
    -0.0667,
)

LATENTS_STD: tuple[float, ...] = (
    0.4765,
    1.0364,
    0.4514,
    1.1677,
    0.5313,
    0.4990,
    0.4818,
    0.5013,
    0.8158,
    1.0344,
    0.5894,
    1.0901,
    0.6885,
    0.6165,
    0.8454,
    0.4978,
    0.5759,
    0.3523,
    0.7135,
    0.6804,
    0.5833,
    1.4146,
    0.8986,
    0.5659,
    0.7069,
    0.5338,
    0.4889,
    0.4917,
    0.4069,
    0.4999,
    0.6866,
    0.4093,
    0.5709,
    0.6065,
    0.6415,
    0.4944,
    0.5726,
    1.2042,
    0.5458,
    1.6887,
    0.3971,
    1.0600,
    0.3943,
    0.5537,
    0.5444,
    0.4089,
    0.7468,
    0.7744,
)

_RESNET_INNER_NORM_EPS = 1e-8
_TURBO_TRAINING_PREFIXES = ("aligned_feature_projection_heads.",)
_CANVAS_COLOR = (255, 255, 255)


def _act_fn(name: str) -> nn.Module:
    if name == "silu":
        return nn.SiLU()
    if name == "relu":
        return nn.ReLU()
    raise ValueError(f"Unsupported activation {name!r}")


def pad_time_replicate(x: torch.Tensor, kernel_t: int) -> torch.Tensor:
    if kernel_t == 1:
        return x
    pad = (kernel_t - 1) // 2
    if pad == 0:
        return x
    if x.device.type == "supa" and x.ndim == 5:
        t = x.shape[2]
        idx = torch.tensor([0] * pad + list(range(t)) + [t - 1] * pad, device=x.device, dtype=torch.long)
        x_t = x.transpose(0, 2).contiguous()
        return x_t.index_select(0, idx).transpose(0, 2).contiguous()
    return torch.cat([x[:, :, :1]] * pad + [x] + [x[:, :, -1:]] * pad, dim=2)


def rms_norm_channels(x: torch.Tensor, eps: float) -> torch.Tensor:
    if x.device.type == "supa" and x.ndim == 5:
        n, c, t, h, w = x.shape
        # Move T to dim 0 first so Split_2 becomes Split_0 cleanly before channel-last norm.
        x_t = x.transpose(0, 2).contiguous()  # (t, c, n, h, w)
        x_cl = x_t.view(t, c, n * h * w).transpose(1, 2).contiguous()  # (t, n*h*w, c)
        xf = x_cl.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        y_t = (xf * inv).to(x.dtype).transpose(1, 2).contiguous().view(t, c, n, h, w)
        return y_t.transpose(0, 2).contiguous()
    variance = x.float().pow(2).mean(dim=1, keepdim=True)
    return (x * torch.rsqrt(variance + eps)).to(x.dtype)


def unpatchify(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    if patch_size == 1:
        return x
    if x.dim() == 4:
        return rearrange(x, "b (c r q) h w -> b c (h q) (w r)", q=patch_size, r=patch_size)
    if x.device.type == "supa":
        b, crq, f, h, w = x.shape
        c = crq // (patch_size * patch_size)
        t = x.transpose(1, 2).contiguous().view(b * f * c, patch_size, patch_size, h * w)
        t = t.transpose(1, 2).contiguous().view(b * f, c * patch_size * patch_size, h, w)
        y = torch.nn.functional.pixel_shuffle(t, patch_size)
        return y.view(b, f, c, h * patch_size, w * patch_size).transpose(1, 2).contiguous()
    return rearrange(x, "b (c r q) f h w -> b c f (h q) (w r)", q=patch_size, r=patch_size)


class Magi2TurboConv3d(nn.Module):
    def __init__(self, *, in_channels: int, out_channels: int, kernel_size: int | tuple[int, int, int] = 3) -> None:
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size, kernel_size)
        self.kernel_t = kernel_size[0]
        self.conv = nn.Conv3d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=(0, kernel_size[1] // 2, kernel_size[2] // 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(pad_time_replicate(x, self.kernel_t))


class Magi2TurboDepthwiseConv3d(nn.Module):
    def __init__(self, *, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1) -> None:
        super().__init__()
        self.kernel_t = kernel_size
        self.depthwise_conv = nn.Conv3d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            stride=stride,
            groups=in_channels,
            padding=(0, kernel_size // 2, kernel_size // 2),
        )
        self.pointwise_conv = nn.Conv3d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise_conv(self.depthwise_conv(pad_time_replicate(x, self.kernel_t)))


class Magi2TurboResnetBlock(nn.Module):
    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        norm_eps: float,
        is_dw_conv: bool,
        dw_kernel_size: int,
        after_upsample: bool = False,
    ) -> None:
        super().__init__()
        conv_cls = Magi2TurboDepthwiseConv3d if is_dw_conv else Magi2TurboConv3d
        kernel_size = dw_kernel_size if is_dw_conv else 3
        self.norm_eps = norm_eps
        self.nonlinearity = _act_fn("relu" if after_upsample else "silu")
        self.nonlinearity2 = _act_fn("silu")
        self.conv1 = conv_cls(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size)
        self.conv2 = conv_cls(in_channels=out_channels, out_channels=out_channels, kernel_size=kernel_size)
        self.conv_shortcut = conv_cls(in_channels=in_channels, out_channels=out_channels, kernel_size=1) if in_channels != out_channels else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.nonlinearity(rms_norm_channels(x, eps=_RESNET_INNER_NORM_EPS)))
        h = self.conv2(self.nonlinearity2(rms_norm_channels(h, eps=_RESNET_INNER_NORM_EPS)))
        if self.conv_shortcut is not None:
            x = self.conv_shortcut(rms_norm_channels(x, eps=self.norm_eps))
        return h + x


class Magi2TurboMidBlock(nn.Module):
    def __init__(self, *, dim: int, num_layers: int, norm_eps: float, is_dw_conv: bool, dw_kernel_size: int) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [
                Magi2TurboResnetBlock(
                    in_channels=dim,
                    out_channels=dim,
                    norm_eps=norm_eps,
                    is_dw_conv=is_dw_conv,
                    dw_kernel_size=dw_kernel_size,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for resnet in self.resnets:
            x = resnet(x)
        return x


class Magi2TurboUpsample(nn.Module):
    def __init__(self, *, dim: int, temporal: bool) -> None:
        super().__init__()
        self.temporal = temporal
        self.resample = nn.Sequential(
            nn.Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
            nn.Conv2d(dim, dim, 3, padding=1),
        )
        if temporal:
            self.time_conv = Magi2TurboConv3d(in_channels=dim, out_channels=dim * 2, kernel_size=(3, 1, 1))

    def forward(self, x: torch.Tensor, *, is_first_chunk: bool) -> torch.Tensor:
        batch = x.shape[0]
        if x.device.type == "supa" and batch == 1:
            if self.temporal:
                tc = self.time_conv(x)
                _, nc, t, h, w = tc.shape
                c = nc // 2
                x_t = tc[0].view(2, c, t, h, w).permute(2, 0, 1, 3, 4).contiguous().view(t * 2, c, h, w)
                if is_first_chunk:
                    idx = torch.arange(1, t * 2, device=x.device, dtype=torch.long)
                    x_t = x_t.index_select(0, idx).contiguous()
            else:
                x_t = x[0].transpose(0, 1).contiguous()
            x_t = self.resample(x_t)
            return x_t.transpose(0, 1).contiguous().unsqueeze(0)
        if self.temporal:
            x = rearrange(self.time_conv(x), "b (n c) t h w -> b c (t n) h w", n=2)
            if is_first_chunk:
                x = x[:, :, 1:]
        x = rearrange(x, "b c t h w -> (b t) c h w")
        x = self.resample(x)
        return rearrange(x, "(b t) c h w -> b c t h w", b=batch)


class Magi2TurboUpBlock(nn.Module):
    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        num_layers: int,
        norm_eps: float,
        upsample: bool,
        spatio_only: bool,
        is_dw_conv: bool,
        dw_kernel_size: int,
    ) -> None:
        super().__init__()
        self.conv_in = (
            Magi2TurboResnetBlock(
                in_channels=in_channels,
                out_channels=out_channels,
                norm_eps=norm_eps,
                is_dw_conv=is_dw_conv,
                dw_kernel_size=dw_kernel_size,
            )
            if in_channels != out_channels
            else None
        )
        self.upsamplers = nn.ModuleList([Magi2TurboUpsample(dim=out_channels, temporal=not spatio_only)]) if upsample else None
        self.resnets = nn.ModuleList(
            [
                Magi2TurboResnetBlock(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    norm_eps=norm_eps,
                    is_dw_conv=is_dw_conv,
                    dw_kernel_size=dw_kernel_size,
                    after_upsample=upsample,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, x: torch.Tensor, *, is_first_chunk: bool) -> torch.Tensor:
        if self.conv_in is not None:
            x = self.conv_in(x)
        if self.upsamplers is not None:
            for upsampler in self.upsamplers:
                x = upsampler(x, is_first_chunk=is_first_chunk)
        for resnet in self.resnets:
            x = resnet(x)
        return x


class Magi2TurboConv2dSplitUpsampler(nn.Module):
    def __init__(self, *, in_channels: int, kernel_size: int = 3, stride: tuple[int, int] = (2, 2)) -> None:
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size, padding=kernel_size // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        return rearrange(x, "b (c p1 p2) h w -> b c (h p1) (w p2)", p1=self.stride[0], p2=self.stride[1])


class Magi2TurboDecoder3d(nn.Module):
    def __init__(self, *, arch_config: dict) -> None:
        super().__init__()
        block_out_channels = tuple(reversed(arch_config["decoder_block_out_channels"]))
        layers_per_block = tuple(reversed(arch_config["decoder_layers_per_block"]))
        upsampling = tuple(reversed(arch_config["decoder_spatio_temporal_scaling"]))
        spatio_only = tuple(reversed(arch_config["decoder_spatio_only"]))
        is_dw_conv = tuple(reversed(arch_config["decoder_is_dw_conv"]))
        norm_eps = float(arch_config.get("resnet_norm_eps", 1e-6))
        dw_kernel_size = int(arch_config.get("decoder_dw_kernel_size", 5))
        latent_channels = int(arch_config.get("latent_channels", 48))
        out_channels = int(arch_config.get("out_channels", 3))

        self.patch_size = int(arch_config.get("patch_size", 2))
        self.use_unpatchify = bool(arch_config.get("use_unpatchify", True))
        self.conv_act = _act_fn("silu")

        dim = int(block_out_channels[0])
        self.conv_in = Magi2TurboConv3d(in_channels=latent_channels, out_channels=dim, kernel_size=3)
        self.mid_block = Magi2TurboMidBlock(
            dim=dim,
            num_layers=int(layers_per_block[0]),
            norm_eps=norm_eps,
            is_dw_conv=bool(is_dw_conv[0]),
            dw_kernel_size=dw_kernel_size,
        )
        self.up_blocks = nn.ModuleList()
        for i, out_dim in enumerate(block_out_channels):
            out_dim = int(out_dim)
            self.up_blocks.append(
                Magi2TurboUpBlock(
                    in_channels=dim,
                    out_channels=out_dim,
                    num_layers=int(layers_per_block[i + 1]),
                    norm_eps=norm_eps,
                    upsample=bool(upsampling[i]),
                    spatio_only=bool(spatio_only[i]),
                    is_dw_conv=bool(is_dw_conv[i + 1]),
                    dw_kernel_size=dw_kernel_size,
                )
            )
            dim = out_dim

        if not self.use_unpatchify:
            self.upsampler2d_1 = Magi2TurboConv2dSplitUpsampler(in_channels=dim, kernel_size=3, stride=(2, 2))
            dim = dim // 4
            conv_out_channels = out_channels
        else:
            self.upsampler2d_1 = None
            conv_out_channels = out_channels * (self.patch_size**2)

        self.conv_out = Magi2TurboConv3d(
            in_channels=dim,
            out_channels=conv_out_channels,
            kernel_size=3,
        )

    def forward(self, x: torch.Tensor, *, is_first_chunk: bool) -> torch.Tensor:
        x = self.conv_in(x)
        x = self.mid_block(x)
        for up_block in self.up_blocks:
            x = up_block(x, is_first_chunk=is_first_chunk)
        if self.upsampler2d_1 is not None:
            x = self.conv_act(rms_norm_channels(x, eps=_RESNET_INNER_NORM_EPS))
            batch = x.shape[0]
            x = rearrange(x, "b c t h w -> (b t) c h w")
            x = self.upsampler2d_1(x)
            x = rearrange(x, "(b t) c h w -> b c t h w", b=batch)
        x = rms_norm_channels(x, eps=_RESNET_INNER_NORM_EPS)
        x = self.conv_out(self.conv_act(x))
        return unpatchify(x, patch_size=self.patch_size) if self.use_unpatchify else x


def strip_turbo_vae_state_dict_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    for wrapper_key in ("ema_state_dict", "state_dict"):
        if wrapper_key in state_dict:
            state_dict = state_dict[wrapper_key]
            break
    stripped = {(key[len("module.") :] if key.startswith("module.") else key): value for key, value in state_dict.items()}
    if any(key.startswith("decoder.") for key in stripped):
        return stripped
    return {f"decoder.{key}": value for key, value in stripped.items()}


def _to_thwc_uint8_gpu(pixels: torch.Tensor) -> torch.Tensor:
    clip = pixels[0].float().clamp(-1.0, 1.0)
    return ((clip + 1.0) * 127.5).round().to(torch.uint8).permute(1, 2, 3, 0).contiguous()


class Magi2TurboVAE(nn.Module):
    """Distilled 3D causal-window decoder with multi-GPU parallel temporal windowing."""

    def __init__(
        self,
        *,
        arch_config: dict,
        device: torch.device,
        param_dtype: torch.dtype = torch.bfloat16,
        cpu_offload: bool = False,
    ) -> None:
        super().__init__()
        self.device = device
        self.param_dtype = param_dtype
        self.cpu_offload = cpu_offload
        self.temporal_compression_ratio = 4
        self.first_chunk_size = int(arch_config.get("first_chunk_size", 7))
        self.step_size = int(arch_config.get("step_size", 7))
        self.decoder = Magi2TurboDecoder3d(arch_config=arch_config)
        self._compiled_decoders = None
        self._pinned_host_buf: torch.Tensor | None = None
        self.register_buffer("latents_mean", torch.tensor(LATENTS_MEAN, dtype=torch.float32).view(1, -1, 1, 1, 1), persistent=False)
        self.register_buffer("latents_std", torch.tensor(LATENTS_STD, dtype=torch.float32).view(1, -1, 1, 1, 1), persistent=False)

    def _decode_first_chunk(self, z_win: torch.Tensor) -> torch.Tensor:
        return self.decoder(z_win, is_first_chunk=True)

    def _decode_next_chunk(self, z_win: torch.Tensor) -> torch.Tensor:
        return self.decoder(z_win, is_first_chunk=False)

    def enable_compile(
        self,
        *,
        compile_backend: str = "default",
        compile_options: dict | None = None,
    ) -> None:
        if self._compiled_decoders is not None:
            return
        if compile_backend == "default":
            kwargs = {"options": compile_options} if compile_options else {}
        else:
            if compile_backend not in COMPILE_BACKEND_REGISTER:
                raise ValueError(f"Unsupported compile_backend: {compile_backend}. Available: {list(COMPILE_BACKEND_REGISTER.keys())}")
            kwargs = {"backend": COMPILE_BACKEND_REGISTER[compile_backend]()}
        # Keep compiled callables outside nn.Module._modules so state_dict keys stay clean;
        # distinct methods give first/next chunks separate Dynamo caches without bool-branch guards.
        self._compiled_decoders = {
            True: torch.compile(self._decode_first_chunk, dynamic=None, **kwargs),
            False: torch.compile(self._decode_next_chunk, dynamic=None, **kwargs),
        }

    def close(self) -> None:
        self._compiled_decoders = None
        self._pinned_host_buf = None

    def _pad_to_window_grid(self, z: torch.Tensor) -> tuple[torch.Tensor, int]:
        num_frames = z.shape[2]
        if num_frames < self.first_chunk_size:
            num_padding = self.first_chunk_size - num_frames
        else:
            num_padding = -(num_frames - self.first_chunk_size) % self.step_size
        if num_padding:
            z = torch.cat([z, z[:, :, -1:].repeat(1, 1, num_padding, 1, 1)], dim=2)
        return z, num_padding

    def _window_specs(self, num_frames: int) -> list[tuple[int, int, bool, int, int | None]]:
        first = self.first_chunk_size
        step = self.step_size
        overlap = self.temporal_compression_ratio
        if num_frames == first:
            return [(0, first, True, 0, None)]
        specs: list[tuple[int, int, bool, int, int | None]] = [(0, first + 1, True, 0, -overlap)]
        for start in range(first, num_frames, step):
            is_last = start + step == num_frames
            stop = start + step if is_last else start + step + 1
            specs.append((start - 1, stop, False, overlap, None if is_last else -overlap))
        return specs

    def _unnormalize(self, z: torch.Tensor) -> torch.Tensor:
        mean = self.latents_mean.to(device=z.device, dtype=z.dtype)
        std = self.latents_std.to(device=z.device, dtype=z.dtype)
        return z * std + mean

    def _call_decoder(self, z_win: torch.Tensor, *, is_first_chunk: bool) -> torch.Tensor:
        z_win = z_win.contiguous()
        if self._compiled_decoders is None:
            return self.decoder(z_win, is_first_chunk=is_first_chunk)
        # Mark temporal and spatial chunk dimensions dynamic so any duration or aspect ratio reuses the warmed graph.
        torch._dynamo.mark_dynamic(z_win, 2)
        torch._dynamo.mark_dynamic(z_win, 3)
        torch._dynamo.mark_dynamic(z_win, 4)
        return self._compiled_decoders[is_first_chunk](z_win)

    @torch.no_grad()
    def decode_to_uint8(self, grid_5d: torch.Tensor, *, parallel: bool = True) -> torch.Tensor | None:
        """Decode `(1, 48, T_lat, H_lat, W_lat)` latents into uint8 `(F, H, W, 3)` CPU tensor on rank 0."""
        orig_t = grid_5d.shape[2]
        num_sample_frames = (orig_t - 1) * self.temporal_compression_ratio + 1

        param = next(self.decoder.parameters())
        restore_cpu = False
        if self.cpu_offload and param.device.type == "cpu":
            self.to(self.device)
            param = next(self.decoder.parameters())
            restore_cpu = True

        try:
            # BR166M 5D broadcast/cat on SUPA silently corrupts h=0..3 (top 64px); run tiny latent prep on CPU.
            if grid_5d.device.type == "supa":
                grid_5d = grid_5d.detach().to("cpu", copy=True)
            z = self._unnormalize(grid_5d.float())
            z, num_padding = self._pad_to_window_grid(z)
            if param.device.type != "supa":
                z = z.to(device=param.device, dtype=param.dtype)
            specs = self._window_specs(z.shape[2])

            world_size = dist.get_world_size() if (parallel and dist.is_initialized()) else 1
            rank = dist.get_rank() if (parallel and dist.is_initialized()) else 0

            def _decode_chunk_thwc(start, stop, is_first, tl, tr):
                z_win = z[:, :, start:stop].contiguous()
                if z_win.device != param.device or z_win.dtype != param.dtype:
                    z_win = z_win.to(device=param.device, dtype=param.dtype)
                out = self._call_decoder(z_win, is_first_chunk=is_first)
                if out.device.type == "supa":
                    out_cpu = out.transpose(0, 2).contiguous().cpu().transpose(0, 2)
                    return _to_thwc_uint8_gpu(out_cpu[:, :, tl:tr])
                return _to_thwc_uint8_gpu(out[:, :, tl:tr])

            if world_size == 1 or len(specs) == 1:
                chunks = []
                for start, stop, is_first, tl, tr in specs:
                    chunks.append(_decode_chunk_thwc(start, stop, is_first, tl, tr))
                frames = torch.cat(chunks, dim=0)
            else:
                local_chunks: dict[int, torch.Tensor] = {}
                for win_idx, (start, stop, is_first, tl, tr) in enumerate(specs):
                    if win_idx % world_size != rank:
                        continue
                    local_chunks[win_idx] = _decode_chunk_thwc(start, stop, is_first, tl, tr).contiguous()

                dev = param.device
                if hasattr(torch_device_module, "synchronize"):
                    torch_device_module.synchronize()
                if dev.type == "supa":
                    # Release 720p TurboVAE activation cache before SCCL broadcast so BR166M has ample free HBM.
                    if restore_cpu:
                        self.to("cpu")
                        restore_cpu = False
                    if hasattr(torch_device_module, "empty_cache"):
                        torch_device_module.empty_cache()

                # Step 1: Compute exact per-window shapes deterministically from specs
                # (zero SCCL collective needed for shapes on SUPA).
                if dev.type == "supa":
                    if local_chunks:
                        _c0 = next(iter(local_chunks.values()))
                        h_dec, w_dec = int(_c0.shape[1]), int(_c0.shape[2])
                    else:
                        h_dec, w_dec = int(z.shape[3]) * 16, int(z.shape[4]) * 16
                    win_shapes: list[tuple[int, int, int, int]] = []
                    for _s, _e, _first, tl, tr in specs:
                        n_lat = _e - _s
                        raw_f = (n_lat - 1) * self.temporal_compression_ratio + 1 if _first else n_lat * self.temporal_compression_ratio
                        sl_end = raw_f if tr is None else (raw_f + tr if tr < 0 else tr)
                        sl_start = 0 if tl is None else (raw_f + tl if tl < 0 else tl)
                        win_shapes.append((sl_end - sl_start, h_dec, w_dec, 3))
                else:
                    win_shapes = []
                    for win_idx in range(len(specs)):
                        owner = win_idx % world_size
                        if owner == 0:
                            if rank == 0:
                                win_shapes.append(tuple(int(x) for x in local_chunks[win_idx].shape))
                        else:
                            if rank == 0:
                                s_buf = torch.empty(4, dtype=torch.int64, device=param.device)
                                dist.recv(s_buf, src=owner, tag=win_idx)
                                win_shapes.append(tuple(int(x) for x in s_buf.tolist()))
                            elif rank == owner:
                                s_t = torch.tensor(local_chunks[win_idx].shape, dtype=torch.int64, device=param.device)
                                dist.send(s_t, dst=0, tag=win_idx)

                # Step 2: Pre-allocate CPU destination on rank 0 and stream one window at a time
                # via native int32 staging buffers (dodges MCCL batch_isend_irecv corruption and BR166M uint8/gather_object bugs).
                host_frames = None
                total_decoded_frames = 0
                if rank == 0:
                    total_decoded_frames = sum(s[0] for s in win_shapes)
                    h_out, w_out, c_out = win_shapes[0][1], win_shapes[0][2], win_shapes[0][3]
                    full_elems = total_decoded_frames * h_out * w_out * c_out
                    if self._pinned_host_buf is None or self._pinned_host_buf.numel() < full_elems:
                        if dev.type == "supa":
                            self._pinned_host_buf = torch.empty(full_elems, dtype=torch.uint8, device="cpu")
                        else:
                            try:
                                self._pinned_host_buf = torch.empty(full_elems, dtype=torch.uint8, device="cpu", pin_memory=True)
                            except RuntimeError:
                                self._pinned_host_buf = torch.empty(full_elems, dtype=torch.uint8, device="cpu")
                    host_frames = self._pinned_host_buf[:full_elems].view(total_decoded_frames, h_out, w_out, c_out)

                frame_cursor = 0
                recv_buf: torch.Tensor | None = None
                for win_idx in range(len(specs)):
                    owner = win_idx % world_size
                    if owner == 0:
                        if rank == 0:
                            chunk = local_chunks.pop(win_idx)
                            n_f = chunk.shape[0]
                            host_frames[frame_cursor : frame_cursor + n_f].copy_(chunk, non_blocking=False)
                            frame_cursor += n_f
                            del chunk
                    else:
                        shp = win_shapes[win_idx]
                        nbytes = shp[0] * shp[1] * shp[2] * shp[3]
                        if dev.type == "supa" and nbytes % 4 == 0:
                            # Use dist.broadcast on SUPA (dodges SCCL p2p send/recv ProcessGroupSCCL.cpp:1177 bug on >8 windows).
                            n_i32 = nbytes // 4
                            if recv_buf is None or recv_buf.dtype != torch.int32 or recv_buf.numel() < n_i32:
                                recv_buf = torch.empty(n_i32, dtype=torch.int32, device=dev)
                            slot_i32 = recv_buf[:n_i32]
                            if rank == owner:
                                chunk_cpu = local_chunks.pop(win_idx).contiguous().view(-1)
                                slot_i32.copy_(chunk_cpu.view(torch.int32), non_blocking=False)
                                del chunk_cpu
                            dist.broadcast(slot_i32, src=owner)
                            if rank == 0:
                                if hasattr(torch_device_module, "synchronize"):
                                    torch_device_module.synchronize()
                                n_f = shp[0]
                                host_frames[frame_cursor : frame_cursor + n_f].copy_(slot_i32.cpu().view(torch.uint8).view(shp), non_blocking=False)
                                frame_cursor += n_f
                        else:
                            if rank == 0:
                                if recv_buf is None or recv_buf.dtype != torch.uint8 or recv_buf.numel() < nbytes:
                                    recv_buf = torch.empty(nbytes, dtype=torch.uint8, device=dev)
                                slot = recv_buf[:nbytes]
                                if nbytes % 4 == 0:
                                    dist.recv(slot.view(torch.int32), src=owner, tag=10000 + win_idx)
                                elif nbytes % 2 == 0:
                                    dist.recv(slot.view(torch.int16), src=owner, tag=10000 + win_idx)
                                else:
                                    dist.recv(slot, src=owner, tag=10000 + win_idx)
                                if hasattr(torch_device_module, "synchronize"):
                                    torch_device_module.synchronize()
                                n_f = shp[0]
                                host_frames[frame_cursor : frame_cursor + n_f].copy_(slot.view(shp), non_blocking=False)
                                frame_cursor += n_f
                            elif rank == owner:
                                chunk = local_chunks.pop(win_idx).contiguous().view(-1)
                                if chunk.device != dev:
                                    chunk = chunk.to(dev, non_blocking=False)
                                if chunk.numel() % 4 == 0:
                                    dist.send(chunk.view(torch.int32), dst=0, tag=10000 + win_idx)
                                elif chunk.numel() % 2 == 0:
                                    dist.send(chunk.view(torch.int16), dst=0, tag=10000 + win_idx)
                                else:
                                    dist.send(chunk, dst=0, tag=10000 + win_idx)
                                del chunk

                del recv_buf
                if rank != 0:
                    return None
                if num_padding:
                    host_frames = host_frames[: -num_padding * self.temporal_compression_ratio]
                return host_frames[:num_sample_frames]

            if num_padding:
                frames = frames[: -num_padding * self.temporal_compression_ratio]
            frames = frames[:num_sample_frames]
            needed = frames.numel()
            if self._pinned_host_buf is None or self._pinned_host_buf.numel() < needed:
                try:
                    self._pinned_host_buf = torch.empty(needed, dtype=torch.uint8, device="cpu", pin_memory=True)
                except RuntimeError:
                    self._pinned_host_buf = torch.empty(needed, dtype=torch.uint8, device="cpu")
            host_frames = self._pinned_host_buf[:needed].view(frames.shape)
            if frames.device.type == "cpu":
                return frames.contiguous()
            host_frames.copy_(frames, non_blocking=False)
            return host_frames
        finally:
            if restore_cpu:
                self.to("cpu")
                torch_device_module.empty_cache()


def load_magi2_turbo_vae(
    *,
    component_path: str,
    device: torch.device,
    param_dtype: torch.dtype = torch.bfloat16,
    cpu_offload: bool = False,
    use_compile: bool = False,
    compile_backend: str = "default",
    compile_options: dict | None = None,
) -> Magi2TurboVAE:
    cfg_path = os.path.join(component_path, "config.json")
    if not os.path.isfile(cfg_path):
        cfg_files = [f for f in os.listdir(component_path) if f.endswith(".json")]
        if not cfg_files:
            raise FileNotFoundError(f"No TurboVAE config json under {component_path}")
        cfg_path = os.path.join(component_path, sorted(cfg_files)[0])
    with open(cfg_path, encoding="utf-8") as f:
        arch_config = json.load(f)

    with torch.device("meta"):
        vae = Magi2TurboVAE(
            arch_config=arch_config,
            device=device,
            param_dtype=param_dtype,
            cpu_offload=cpu_offload,
        )

    safetensors_path = os.path.join(component_path, "model.safetensors")
    ckpt_path = os.path.join(component_path, "checkpoint.ckpt")
    if os.path.isfile(safetensors_path):
        raw_ckpt = load_file(safetensors_path, device="cpu")
    elif os.path.isfile(ckpt_path):
        try:
            raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        except (pickle.UnpicklingError, AttributeError):
            raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    else:
        raise FileNotFoundError(f"No model.safetensors or checkpoint.ckpt under {component_path}")

    state = strip_turbo_vae_state_dict_prefix(raw_ckpt)
    del raw_ckpt
    restore_vae_weights(state)
    target_device = torch.device("cpu") if cpu_offload else device
    casted = {name: tensor.to(device=target_device, dtype=param_dtype) for name, tensor in state.items() if not name.startswith(_TURBO_TRAINING_PREFIXES)}
    del state

    vae.latents_mean = torch.tensor(LATENTS_MEAN, dtype=torch.float32, device=target_device).view(1, -1, 1, 1, 1)
    vae.latents_std = torch.tensor(LATENTS_STD, dtype=torch.float32, device=target_device).view(1, -1, 1, 1, 1)
    vae.load_state_dict(casted, strict=True, assign=True)
    for p in vae.parameters():
        p.requires_grad = False
    vae.eval()
    if use_compile:
        vae.enable_compile(compile_backend=compile_backend, compile_options=compile_options)
    logger.info(f"[magi2] loaded TurboVAE from {component_path} (dtype={param_dtype}, compile={use_compile})")
    return vae


def resize_pad(image: Image.Image, *, height: int, width: int) -> Image.Image:
    source_w, source_h = image.size
    if source_w <= 0 or source_h <= 0:
        raise ValueError(f"Invalid conditioning image size {image.size}")
    scale = min(width / source_w, height / source_h)
    target_w = max(1, round(source_w * scale))
    target_h = max(1, round(source_h * scale))
    resized = image.convert("RGB").resize((target_w, target_h), resample=Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), _CANVAS_COLOR)
    canvas.paste(resized, ((width - target_w) // 2, (height - target_h) // 2))
    return canvas


def target_size(image: Image.Image, *, generation_height: int, generation_width: int) -> tuple[int, int]:
    long_edge = max(generation_height, generation_width)
    if image.width > image.height:
        return round(image.height * long_edge / image.width), long_edge
    return long_edge, round(image.width * long_edge / image.height)


def aligned_size(height: int, width: int, *, align: int = 32) -> tuple[int, int]:
    return max(align, height - height % align), max(align, width - width % align)


def resizecrop(image: Image.Image, target_h: int, target_w: int) -> Image.Image:
    """Center-crop `image` to `target_h:target_w` aspect ratio (matches official MAGI-2)."""
    w, h = image.size
    if w == target_w and h == target_h:
        return image
    if h / w > target_h / target_w:
        new_w, new_h = int(w), int(int(w) * target_h / target_w)
    else:
        new_w, new_h = int(int(h) * target_w / target_h), int(h)
    left, top = (w - new_w) / 2, (h - new_h) / 2
    return image.crop((left, top, (w + new_w) / 2, (h + new_h) / 2))


def _load_wan_vae(path: str, device: torch.device, cpu_offload: bool, dtype: torch.dtype) -> Wan2_2_VAE:
    target = torch.device("cpu") if cpu_offload else device
    # Map the source checkpoint before casting once to the requested precision.
    if os.path.isfile(path) and path.endswith(".pth") and zipfile.is_zipfile(path):
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        state = state.get("model_state", state)
        if any(isinstance(value, torch.Tensor) and value.dtype == torch.float8_e4m3fn for value in state.values()):
            restore_vae_weights(state)
        with torch.device("meta"):
            vae = Wan2_2_VAE(z_dim=48, dtype=dtype, device="meta", cpu_offload=cpu_offload, dummy_model=True)
        vae.model.load_state_dict(state, assign=True)
        vae.model.to(device=target, dtype=vae.dtype)
        if GET_USE_CHANNELS_LAST_3D():
            convert_to_channels_last_3d(vae.model)
        vae.device = target
        vae.mean, vae.std, vae.inv_std = get_wan22_vae_scale(vae.dtype, target)
        vae.scale = [vae.mean, vae.inv_std]
        return vae
    return Wan2_2_VAE(vae_path=path, z_dim=48, dtype=dtype, device=target, cpu_offload=cpu_offload)


class Magi2WanImageVAE:
    """Wrap Wan2.2 48-ch VAE for TI2V reference encoding & fallback non-turbo video decode."""

    def __init__(
        self,
        *,
        vae_pth: str,
        device: torch.device,
        cpu_offload: bool = False,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.vae = _load_wan_vae(os.fspath(vae_pth), device, cpu_offload, dtype)
        self.device = device
        self.ref_align = 32

    @torch.no_grad()
    def encode_images(
        self,
        images: list[Image.Image],
        *,
        preview_height: int,
        preview_width: int,
    ) -> tuple[torch.Tensor, list[tuple[int, int]], list[int]]:
        patches: list[torch.Tensor] = []
        latent_hw: list[tuple[int, int]] = []
        patch_counts: list[int] = []
        for image in images:
            height, width = target_size(image, generation_height=preview_height, generation_width=preview_width)
            fitted = resize_pad(image, height=height, width=width)
            ah, aw = aligned_size(height, width, align=self.ref_align)
            if fitted.size != (aw, ah):
                fitted = fitted.resize((aw, ah), resample=Image.Resampling.LANCZOS)
            pixels = torch.from_numpy(np.asarray(fitted.convert("RGB"), dtype=np.float32))
            pixels = pixels.permute(2, 0, 1) / 127.5 - 1.0
            pixels = pixels.to(device=self.device, dtype=self.vae.dtype).unsqueeze(0).unsqueeze(2)
            encoded = self.vae.encode(pixels)
            latent = encoded[:, 0]
            channels, lat_h, lat_w = latent.shape
            patches.append(latent.reshape(channels, lat_h * lat_w).t().float().contiguous())
            latent_hw.append((lat_h, lat_w))
            patch_counts.append(lat_h * lat_w)
        return torch.cat(patches, dim=0), latent_hw, patch_counts

    @torch.no_grad()
    def decode_to_uint8(self, grid_5d: torch.Tensor, *, parallel: bool = False) -> torch.Tensor | None:
        """Stream causal latent frames, collecting only uint8 pixels on rank zero."""
        model = self.vae.model
        world = dist.get_world_size() if parallel and dist.is_initialized() else 1
        rank = dist.get_rank() if world > 1 else 0
        z = grid_5d.to(device=self.device, dtype=self.vae.dtype)
        scale = [x.to(self.device) for x in self.vae.scale]
        slices = None
        if world > 1:
            slices, widths = model.decoder.width_slices(z.shape[-1], rank, world)
        frames = []
        with temporary_device_weights(model.conv2, model.decoder, device=self.device, enabled=self.vae.cpu_offload):
            for i, latent in enumerate(z.split(1, dim=2)):
                pixels = model.cached_decode_withflag(latent, scale, i == 0, i == z.shape[2] - 1, width_slices=slices)
                clip = _to_thwc_uint8_gpu(pixels)
                if world > 1:
                    # Widths can differ by one latent column. Gather equal-sized
                    # buffers, removing any right padding before concatenation.
                    if clip.size(2) < max(widths):
                        clip = torch.nn.functional.pad(clip, (0, 0, 0, max(widths) - clip.size(2)))
                    parts = [torch.empty_like(clip) for _ in range(world)] if rank == 0 else None
                    dist.gather(clip, parts, dst=0)
                    if rank:
                        continue
                    clip = torch.cat([part[:, :, :w] for part, w in zip(parts, widths)], dim=2)
                frames.append(clip.cpu())
        return torch.cat(frames) if rank == 0 else None

    @torch.no_grad()
    def encode_first_frame(self, image: Image.Image, *, width: int, height: int) -> torch.Tensor:
        """Encode official MAGI-2 I2V first frame -> `[48, 1, H//16, W//16]` normalized latent on CPU."""
        cropped = resizecrop(image, height, width).resize((width, height), Image.Resampling.LANCZOS)
        pixels = torch.from_numpy(np.asarray(cropped, dtype=np.float32) / 255.0).permute(2, 0, 1)
        pixels = (2.0 * pixels - 1.0).to(device=self.device, dtype=self.vae.dtype)
        encoded = self.vae.encode(pixels[None, :, None])
        return encoded.float().cpu()

    @torch.no_grad()
    def encode_frames(self, frames: np.ndarray) -> torch.Tensor:
        """Encode `[T, H, W, 3]` uint8 frames -> `[48, T_lat, H//16, W//16]` normalized latent on CPU."""
        pixels = torch.as_tensor(frames).to(self.device).permute(3, 0, 1, 2).unsqueeze(0)
        pixels = pixels.to(torch.float32).div_(127.5).sub_(1.0)
        encoded = self.vae.encode(pixels.to(self.vae.dtype))
        return encoded.float().cpu()
