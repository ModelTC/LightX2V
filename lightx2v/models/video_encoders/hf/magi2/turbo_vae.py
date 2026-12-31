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
import torch.nn.functional as F
from PIL import Image
from einops import rearrange
from loguru import logger
from safetensors.torch import load_file
from torch import nn

from lightx2v.common.offload.module_adapter import temporary_device_weights
from lightx2v.models.networks.magi2.vae_quant import restore_vae_weights
from lightx2v.models.video_encoders.hf.wan.checkpoint import convert_to_channels_last_3d, use_channels_last_3d
from lightx2v.models.video_encoders.hf.wan.vae_2_2 import Wan2_2_VAE, get_wan22_vae_scale
from lightx2v.utils.registry_factory import COMPILE_BACKEND_REGISTER
from lightx2v_platform.base.global_var import AI_DEVICE
from lightx2v_platform.ops.magi2 import get_extension

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - host dependent
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

torch_device_module = getattr(torch, AI_DEVICE)
_collect_windows = get_extension("turbo_vae", "collect_windows")
_collect_host_windows = get_extension("turbo_vae", "collect_host_windows")
_upsample_one = get_extension("turbo_vae", "upsample_one")
_resolve_window_sizes = get_extension("turbo_vae", "resolve_window_sizes")
_is_plain_layout = get_extension("turbo_vae", "is_plain_layout")
_triton_grid_cap = get_extension("turbo_vae", "triton_grid_cap")
_triton_block_p = get_extension("turbo_vae", "triton_block_p")
_has_custom_rms_norm = get_extension("turbo_vae", "rms_norm_channels") is not None
_has_custom_pad_time = get_extension("turbo_vae", "pad_time_replicate") is not None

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
_FUSED_NORM_CHANNELS = (64, 128, 256, 512)
_ACT_TO_CODE = {None: 0, "silu": 1, "relu": 2}
_CONV3D_MAX_SLICE_BYTES = 384 << 20
_CUDA_GRID_CAP_CACHE: dict[int, int] = {}


if _TRITON_AVAILABLE:

    @triton.jit
    def _channel_rmsnorm_act_kernel(
        x_ptr,
        y_ptr,
        num_slices,
        t_dim,
        pixels,
        eps,
        channels: tl.constexpr,
        block_p: tl.constexpr,
        act: tl.constexpr,
        transposed: tl.constexpr,
    ):
        """One-pass channel RMSNorm + optional SiLU/ReLU emitting contiguous NCDHW output.

        When ``transposed`` is False the input is contiguous ``(B, C, T*H*W)``; when True
        the input is a zero-copy ``(B, T, C, H, W)`` view (such as ``Magi2TurboUpsample``
        output) and the store fuses the transpose back to contiguous ``(B, C, T, H, W)``.
        """
        pid = tl.program_id(0).to(tl.int64)
        nprogs = tl.num_programs(0).to(tl.int64)
        zero64 = tl.full((), 0, tl.int64)
        num_slices = zero64 + num_slices
        t_dim = zero64 + t_dim
        pixels = zero64 + pixels
        p_blocks = tl.cdiv(pixels, block_p)
        total_tasks = num_slices * p_blocks
        offs_c = tl.arange(0, channels).to(tl.int64)
        offs_p = tl.arange(0, block_p).to(tl.int64)
        c_pixels = channels * pixels
        t_pixels = t_dim * pixels

        for task in range(pid, total_tasks, nprogs):
            s = task // p_blocks
            pb = task % p_blocks
            p_idx = pb * block_p + offs_p
            p_mask = p_idx < pixels
            in_base = s * c_pixels + offs_c[:, None] * pixels + p_idx[None, :]
            x = tl.load(x_ptr + in_base, mask=p_mask[None, :], other=0.0).to(tl.float32)
            mean_sq = tl.sum(x * x, axis=0) / channels
            inv = tl.rsqrt(mean_sq + eps)
            out = (x * inv[None, :]).to(y_ptr.dtype.element_ty)
            if act == 1:
                z = out.to(tl.float32)
                out = (z / (1.0 + tl.exp(-z))).to(y_ptr.dtype.element_ty)
            elif act == 2:
                out = tl.where(out < 0.0, 0.0, out).to(y_ptr.dtype.element_ty)
            if transposed:
                bi = s // t_dim
                ti = s % t_dim
                out_slice_off = (bi * channels) * t_pixels + ti * pixels
                out_base = out_slice_off + offs_c[:, None] * t_pixels + p_idx[None, :]
                tl.store(y_ptr + out_base, out, mask=p_mask[None, :])
            else:
                tl.store(y_ptr + in_base, out, mask=p_mask[None, :])


def _default_triton_grid_cap(device: torch.device) -> int:
    if _triton_grid_cap is not None:
        return _triton_grid_cap(device)
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        cap = _CUDA_GRID_CAP_CACHE.get(idx)
        if cap is None:
            cap = max(1, torch.cuda.get_device_properties(idx).multi_processor_count * 4)
            _CUDA_GRID_CAP_CACHE[idx] = cap
        return cap
    return 48


def _default_triton_block_p(channels: int) -> int:
    if _triton_block_p is not None:
        return _triton_block_p(channels)
    if channels <= 128:
        return 64
    if channels <= 256:
        return 32
    return 16


def _try_fused_rms_norm_channels(x: torch.Tensor, eps: float, act: str | None = None) -> torch.Tensor | None:
    if (
        not _TRITON_AVAILABLE
        or _has_custom_rms_norm
        or act not in _ACT_TO_CODE
        or x.device.type not in ("cuda", "npu")
        or x.dtype not in (torch.bfloat16, torch.float16)
        or x.ndim != 5
        or x.size(1) not in _FUSED_NORM_CHANNELS
        or x.numel() == 0
        or (torch.is_grad_enabled() and x.requires_grad)
        or torch.compiler.is_compiling()
    ):
        return None
    is_contig = x.is_contiguous()
    if not is_contig and not x.transpose(1, 2).is_contiguous():
        return None
    if _is_plain_layout is not None and not _is_plain_layout(x):
        return None

    b, c, t, h, w = x.shape
    out = torch.empty((b, c, t, h, w), dtype=x.dtype, device=x.device)
    if is_contig:
        num_slices = b
        t_dim = 1
        pixels = t * h * w
    else:
        num_slices = b * t
        t_dim = t
        pixels = h * w

    block_p = _default_triton_block_p(c)
    total_tasks = num_slices * triton.cdiv(pixels, block_p)
    grid = (min(_default_triton_grid_cap(x.device), total_tasks),)
    _channel_rmsnorm_act_kernel[grid](
        x,
        out,
        num_slices,
        t_dim,
        pixels,
        eps,
        channels=c,
        block_p=block_p,
        act=_ACT_TO_CODE[act],
        transposed=not is_contig,
    )
    return out


def _temporal_chunk_sizes(frames: int, bytes_per_frame: int, max_slice_bytes: int) -> list[int] | None:
    if frames <= 1 or bytes_per_frame <= 0 or max_slice_bytes <= 0:
        return None
    if frames * bytes_per_frame <= max_slice_bytes:
        return None
    max_frames = max(1, max_slice_bytes // bytes_per_frame)
    if max_frames >= frames:
        return None
    num_chunks = (frames + max_frames - 1) // max_frames
    base_len, rem = divmod(frames, num_chunks)
    return [base_len + (1 if idx < rem else 0) for idx in range(num_chunks)]


def _act_fn(name: str) -> nn.Module:
    if name == "silu":
        return nn.SiLU()
    if name == "relu":
        return nn.ReLU()
    raise ValueError(f"Unsupported activation {name!r}")


def _select_vae_op(default):
    return get_extension("turbo_vae", default.__name__, default)


@_select_vae_op
def pad_time_replicate(x: torch.Tensor, kernel_t: int) -> torch.Tensor:
    if kernel_t == 1:
        return x
    pad = (kernel_t - 1) // 2
    left = x[:, :, :1].repeat(1, 1, pad, 1, 1)
    right = x[:, :, -1:].repeat(1, 1, pad, 1, 1)
    return torch.cat([left, x, right], dim=2)


@_select_vae_op
def rms_norm_channels(x: torch.Tensor, eps: float) -> torch.Tensor:
    fused = _try_fused_rms_norm_channels(x, eps, act=None)
    if fused is not None:
        return fused
    variance = x.float().pow(2).mean(dim=1, keepdim=True)
    return (x * torch.rsqrt(variance + eps)).to(x.dtype)


@_select_vae_op
def rms_norm_channels_act(x: torch.Tensor, eps: float, act: str | None = None) -> torch.Tensor:
    fused = _try_fused_rms_norm_channels(x, eps, act=act)
    if fused is not None:
        return fused
    y = rms_norm_channels(x, eps=eps)
    if act == "silu":
        return F.silu(y)
    if act == "relu":
        return F.relu(y)
    return y


@_select_vae_op
def unpatchify(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    if patch_size == 1:
        return x
    if x.dim() == 4:
        return rearrange(x, "b (c r q) h w -> b c (h q) (w r)", q=patch_size, r=patch_size)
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
        temporal_pad = (self.kernel_t - 1) // 2
        if (
            temporal_pad > 0
            and self.kernel_t % 2 == 1
            and self.conv.stride[0] == 1
            and self.conv.dilation[0] == 1
            and not _has_custom_pad_time
            and x.device.type in ("cuda", "npu")
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        ):
            bytes_per_frame = x.size(0) * x.size(1) * x.size(3) * x.size(4) * x.element_size()
            chunk_sizes = _temporal_chunk_sizes(x.size(2), bytes_per_frame, _CONV3D_MAX_SLICE_BYTES)
            if chunk_sizes is not None:
                t_total = x.size(2)
                out: torch.Tensor | None = None
                t0 = 0
                for cur in chunk_sizes:
                    t1 = t0 + cur
                    parts: list[torch.Tensor] = []
                    if t0 < temporal_pad:
                        parts.append(x[:, :, :1].repeat(1, 1, temporal_pad - t0, 1, 1))
                    parts.append(x[:, :, max(0, t0 - temporal_pad) : min(t_total, t1 + temporal_pad)])
                    if t1 + temporal_pad > t_total:
                        parts.append(x[:, :, -1:].repeat(1, 1, t1 + temporal_pad - t_total, 1, 1))
                    x_slice = parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)
                    y_slice = self.conv(x_slice)
                    if out is None:
                        out = torch.empty(
                            (y_slice.size(0), y_slice.size(1), t_total, y_slice.size(3), y_slice.size(4)),
                            dtype=y_slice.dtype,
                            device=y_slice.device,
                        )
                    out[:, :, t0:t1].copy_(y_slice)
                    del x_slice, y_slice, parts
                    t0 = t1
                assert out is not None
                return out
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

    @staticmethod
    def _fused_act_name(module: nn.Module) -> str | None:
        if type(module) is nn.SiLU:
            return "silu"
        if type(module) is nn.ReLU:
            return "relu"
        return None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        act1 = self._fused_act_name(self.nonlinearity)
        if act1 is not None:
            h = rms_norm_channels_act(x, eps=_RESNET_INNER_NORM_EPS, act=act1)
        else:
            h = self.nonlinearity(rms_norm_channels(x, eps=_RESNET_INNER_NORM_EPS))
        h = self.conv1(h)
        act2 = self._fused_act_name(self.nonlinearity2)
        if act2 is not None:
            h = rms_norm_channels_act(h, eps=_RESNET_INNER_NORM_EPS, act=act2)
        else:
            h = self.nonlinearity2(rms_norm_channels(h, eps=_RESNET_INNER_NORM_EPS))
        h = self.conv2(h)
        residual = rms_norm_channels(x, eps=self.norm_eps) if self.conv_shortcut is not None else x
        del x
        if self.conv_shortcut is not None:
            residual = self.conv_shortcut(residual)
        if not torch.is_grad_enabled() and not torch.compiler.is_compiling() and h.dtype == residual.dtype:
            h.add_(residual)
            return h
        return h + residual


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
        if _upsample_one is not None and batch == 1:
            return _upsample_one(self, x, is_first_chunk=is_first_chunk)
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
            if type(self.conv_act) is nn.SiLU:
                x = rms_norm_channels_act(x, eps=_RESNET_INNER_NORM_EPS, act="silu")
            else:
                x = self.conv_act(rms_norm_channels(x, eps=_RESNET_INNER_NORM_EPS))
            batch = x.shape[0]
            x = rearrange(x, "b c t h w -> (b t) c h w")
            x = self.upsampler2d_1(x)
            x = rearrange(x, "(b t) c h w -> b c t h w", b=batch)
        if type(self.conv_act) is nn.SiLU:
            x = rms_norm_channels_act(x, eps=_RESNET_INNER_NORM_EPS, act="silu")
        else:
            x = self.conv_act(rms_norm_channels(x, eps=_RESNET_INNER_NORM_EPS))
        x = self.conv_out(x)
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


def _to_thwc_uint8_gpu(pixels: torch.Tensor, *, truncate: bool = False) -> torch.Tensor:
    clip = pixels[0].float().clamp(-1.0, 1.0)
    scaled = (clip + 1.0) * 127.5
    if not truncate:
        scaled.round_()
    return scaled.to(torch.uint8).permute(1, 2, 3, 0).contiguous()


class Magi2TurboVAE(nn.Module):
    """Distilled 3D causal-window decoder with multi-GPU parallel temporal windowing."""

    def __init__(
        self,
        *,
        arch_config: dict,
        device: torch.device,
        param_dtype: torch.dtype = torch.bfloat16,
        cpu_offload: bool = False,
        pin_output: bool = True,
    ) -> None:
        super().__init__()
        self.device = device
        self.param_dtype = param_dtype
        self.cpu_offload = cpu_offload
        self.pin_output = pin_output
        self.temporal_compression_ratio = 4
        first_chunk_size = int(arch_config.get("first_chunk_size", 7))
        step_size = int(arch_config.get("step_size", 7))
        if _resolve_window_sizes is not None:
            first_chunk_size, step_size = _resolve_window_sizes(first_chunk_size, step_size)
        self.first_chunk_size = first_chunk_size
        self.step_size = step_size
        self.decoder = Magi2TurboDecoder3d(arch_config=arch_config)
        self._compiled_decoders = None
        self._host_buf: torch.Tensor | None = None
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
        self._host_buf = None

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

    @_select_vae_op
    def _prepare_latents(self, grid_5d, param):
        return self._unnormalize(grid_5d.float()).to(device=param.device, dtype=param.dtype)

    @_select_vae_op
    def _decode_window(self, z, param, spec):
        start, stop, is_first, tl, tr = spec
        out = self._call_decoder(z[:, :, start:stop], is_first_chunk=is_first)
        return out[:, :, tl:tr]

    def _collect_frames(
        self,
        chunks: list[torch.Tensor],
        num_sample_frames: int,
        num_padding: int,
        *,
        owned_output: bool,
        repeat_last_frame: bool,
    ) -> torch.Tensor:
        """Copy each decoded window directly into host memory without a full-clip device concat."""
        del num_padding
        total_decoded = sum(chunk.size(0) for chunk in chunks)
        if total_decoded < num_sample_frames:
            raise RuntimeError(f"MAGI-2 TurboVAE decoded {total_decoded} frames, expected at least {num_sample_frames}")
        if owned_output:
            last_count = num_sample_frames - sum(chunk.size(0) for chunk in chunks[:-1])
            if not 0 < last_count <= chunks[-1].size(0):
                raise RuntimeError("MAGI-2 TurboVAE decoded an unexpected number of frames")
        out_frames = num_sample_frames + int(repeat_last_frame)
        out_shape = (out_frames, *chunks[0].shape[1:])
        if owned_output:
            # A live response must own its storage even when host pinning is disabled.
            host_frames = torch.empty(out_shape, dtype=torch.uint8, device="cpu", pin_memory=self.pin_output)
        else:
            needed = int(np.prod(out_shape))
            if self._host_buf is None or self._host_buf.numel() < needed:
                self._host_buf = torch.empty(needed, dtype=torch.uint8, device="cpu", pin_memory=self.pin_output)
            host_frames = self._host_buf[:needed].view(out_shape)

        cursor = 0
        for chunk in chunks:
            remaining = num_sample_frames - cursor
            if remaining <= 0:
                break
            take = min(remaining, chunk.size(0))
            host_frames[cursor : cursor + take].copy_(chunk[:take], non_blocking=False)
            cursor += take
        if cursor != num_sample_frames:
            raise RuntimeError(f"MAGI-2 TurboVAE collected {cursor} frames, expected {num_sample_frames}")
        if repeat_last_frame:
            host_frames[-1].copy_(host_frames[-2])
        return host_frames

    @torch.no_grad()
    def decode_to_uint8(
        self,
        grid_5d: torch.Tensor,
        *,
        parallel: bool = True,
        owned_output: bool = False,
        repeat_last_frame: bool = False,
        reference_precision: bool = False,
    ) -> torch.Tensor | None:
        """Decode to CPU uint8 THWC on rank 0. Use owned_output to retain frames across requests."""
        if repeat_last_frame and not owned_output:
            raise ValueError("repeat_last_frame requires owned_output=True")
        orig_t = grid_5d.shape[2]
        num_sample_frames = (orig_t - 1) * self.temporal_compression_ratio + 1

        param = next(self.decoder.parameters())
        restore_cpu = False
        if self.cpu_offload and param.device.type == "cpu":
            self.to(self.device)
            param = next(self.decoder.parameters())
            restore_cpu = True

        try:
            if reference_precision:
                # SandAI casts the normalized latent before applying FP32 VAE statistics.
                z = grid_5d.to(device=param.device, dtype=param.dtype)
                z = (z.float() / self.latents_std.reciprocal() + self.latents_mean).to(param.dtype)
            else:
                z = self._prepare_latents(grid_5d, param)
            z, num_padding = self._pad_to_window_grid(z)
            specs = self._window_specs(z.shape[2])

            parallel = parallel and len(specs) > 1 and dist.is_initialized()
            world_size = dist.get_world_size() if parallel else 1
            rank = dist.get_rank() if parallel else 0

            if world_size == 1 and _collect_windows is None and _collect_host_windows is None:
                chunks = [_to_thwc_uint8_gpu(self._decode_window(z, param, spec), truncate=reference_precision) for spec in specs]
            else:
                local_chunks = {i: _to_thwc_uint8_gpu(self._decode_window(z, param, specs[i]), truncate=reference_precision) for i in range(rank, len(specs), world_size)}

                if _collect_host_windows is not None:
                    device = param.device
                    if world_size > 1:
                        # All decoded windows are on the host. Reclaim device memory for the transfer buffer.
                        torch_device_module.synchronize()
                        if restore_cpu:
                            self.to("cpu")
                            restore_cpu = False
                        torch_device_module.empty_cache()
                    return _collect_host_windows(
                        local_chunks,
                        specs,
                        num_sample_frames,
                        device=device,
                        latent_hw=z.shape[-2:],
                        ratio=self.temporal_compression_ratio,
                        repeat_last_frame=repeat_last_frame,
                        rank=rank,
                        world_size=world_size,
                    )

                if _collect_windows is not None:
                    return _collect_windows(local_chunks, len(specs), num_sample_frames, repeat_last_frame=repeat_last_frame, rank=rank, world_size=world_size)

                shape_ops: list[dist.P2POp] = []
                shape_bufs: dict[int, torch.Tensor] = {}
                if rank == 0:
                    for win_idx in range(len(specs)):
                        owner = win_idx % world_size
                        if owner != 0:
                            buf = torch.empty(4, dtype=torch.int64, device=param.device)
                            shape_bufs[win_idx] = buf
                            shape_ops.append(dist.P2POp(dist.irecv, buf, owner))
                else:
                    for win_idx, chunk in local_chunks.items():
                        s_t = torch.tensor(chunk.shape, dtype=torch.int64, device=param.device)
                        shape_bufs[win_idx] = s_t
                        shape_ops.append(dist.P2POp(dist.isend, s_t, 0))
                if shape_ops:
                    for req in dist.batch_isend_irecv(shape_ops):
                        req.wait()

                data_ops: list[dist.P2POp] = []
                ordered: list[torch.Tensor] = []
                if rank == 0:
                    for win_idx in range(len(specs)):
                        owner = win_idx % world_size
                        if owner == 0:
                            ordered.append(local_chunks[win_idx])
                        else:
                            buf = torch.empty(tuple(shape_bufs[win_idx].tolist()), dtype=torch.uint8, device=param.device)
                            ordered.append(buf)
                            data_ops.append(dist.P2POp(dist.irecv, buf, owner))
                else:
                    for chunk in local_chunks.values():
                        data_ops.append(dist.P2POp(dist.isend, chunk, 0))
                if data_ops:
                    for req in dist.batch_isend_irecv(data_ops):
                        req.wait()
                if rank != 0:
                    return None
                chunks = ordered

            return self._collect_frames(chunks, num_sample_frames, num_padding, owned_output=owned_output, repeat_last_frame=repeat_last_frame)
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
    pin_output: bool = True,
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
            pin_output=pin_output,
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
        if use_channels_last_3d():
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

    @torch.no_grad()
    def encode_refinement(self, frames: torch.Tensor, *, width: int, height: int) -> torch.Tensor:
        """Resize every 25 fps RGB frame in space and encode the clip in a single causal Wan pass."""
        num_frames = len(frames)
        if num_frames < 1 or (num_frames - 1) % 4:
            raise ValueError("Wan2.2 refinement requires 4k+1 input frames")

        pixels = torch.empty((1, 3, num_frames, height, width), device=self.device, dtype=self.vae.dtype)
        target = pixels[0].transpose(0, 1)  # [T, C, H, W] view
        batch_size = 16
        for start in range(0, num_frames, batch_size):
            batch = frames[start : start + batch_size].to(device=self.device, dtype=torch.float32, non_blocking=True)
            resized = F.interpolate(batch.permute(0, 3, 1, 2), size=(height, width), mode="bilinear", align_corners=False)
            target[start : start + batch_size].copy_(resized.div_(127.5).sub_(1.0))
            del batch, resized

        return self.vae.encode(pixels).float().contiguous()
