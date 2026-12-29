import gc
import json
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open

from lightx2v.utils.envs import GET_DTYPE
from lightx2v_platform.base.global_var import AI_DEVICE

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:
    triton = None
    tl = None
    _TRITON_AVAILABLE = False

try:
    import torch_npu
except Exception:
    torch_npu = None

torch_device_module = getattr(torch, AI_DEVICE)

CACHE_T = 2
# Plain linear NPU formats: ACL_FORMAT_NCHW (0), ACL_FORMAT_ND (2), and 5D ACL_FORMAT_NCDHW (30).
_PLAIN_NPU_FORMATS = frozenset({0, 2, 30})
_GRID_CAP_CACHE: dict[tuple[str, int], int] = {}


if _TRITON_AVAILABLE:

    @triton.jit
    def _wan_rms_norm_kernel(
        x_ptr,
        gamma_ptr,
        bias_ptr,
        y_ptr,
        num_slices,
        pixels,
        scale,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_P: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        ACT_SILU: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        nprogs = tl.num_programs(0).to(tl.int64)
        zero64 = tl.full((), 0, tl.int64)
        num_slices = zero64 + num_slices
        pixels = zero64 + pixels
        p_blocks = tl.cdiv(pixels, BLOCK_P)
        total_tasks = num_slices * p_blocks
        offs_c = tl.arange(0, BLOCK_C).to(tl.int64)
        c_mask = offs_c < C
        offs_p = tl.arange(0, BLOCK_P).to(tl.int64)
        c_pixels = C * pixels

        g = tl.load(gamma_ptr + offs_c, mask=c_mask, other=0.0).to(tl.float32) * scale
        if HAS_BIAS:
            b = tl.load(bias_ptr + offs_c, mask=c_mask, other=0.0).to(tl.float32)

        for task in range(pid, total_tasks, nprogs):
            s = task // p_blocks
            pb = task % p_blocks
            p_idx = pb * BLOCK_P + offs_p
            p_mask = p_idx < pixels
            mask = c_mask[:, None] & p_mask[None, :]
            base = s * c_pixels + offs_c[:, None] * pixels + p_idx[None, :]
            x = tl.load(x_ptr + base, mask=mask, other=0.0).to(tl.float32)
            inv = tl.rsqrt(tl.maximum(tl.sum(x * x, axis=0), 1e-24))
            val = x * inv[None, :] * g[:, None]
            if HAS_BIAS:
                val = val + b[:, None]
            val = val.to(y_ptr.dtype.element_ty)
            if ACT_SILU:
                vf = val.to(tl.float32)
                val = (vf / (1.0 + tl.exp(-vf))).to(y_ptr.dtype.element_ty)
            tl.store(y_ptr + base, val, mask=mask)


def _get_grid_cap(device: torch.device) -> int:
    idx = device.index if device.index is not None else 0
    key = (device.type, idx)
    cached = _GRID_CAP_CACHE.get(key)
    if cached is not None:
        return cached
    cap = 128
    if device.type == "npu":
        try:
            props = triton.runtime.driver.active.utils.get_device_properties(idx)
            cap = max(1, int(props.get("num_vectorcore", 48)))
        except Exception:
            cap = 48
    elif device.type == "cuda":
        try:
            cap = max(1, torch.cuda.get_device_properties(idx).multi_processor_count * 4)
        except Exception:
            cap = 128
    _GRID_CAP_CACHE[key] = cap
    return cap


def _is_plain_npu_layout(x: torch.Tensor) -> bool:
    if torch_npu is None:
        return False
    try:
        return int(torch_npu.get_npu_format(x)) in _PLAIN_NPU_FORMATS
    except Exception:
        return False


def _try_fused_wan_rmsnorm(
    x: torch.Tensor,
    gamma: torch.Tensor,
    bias: torch.Tensor | float,
    *,
    scale: float,
    silu: bool = False,
) -> torch.Tensor | None:
    if (
        not _TRITON_AVAILABLE
        or x.device.type not in ("cuda", "npu")
        or x.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or x.ndim not in (4, 5)
        or not x.is_contiguous()
        or x.numel() == 0
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
    ):
        return None

    c = x.shape[1]
    if c <= 0 or c > 1024:
        return None

    if x.device.type == "npu" and not _is_plain_npu_layout(x):
        return None

    b = x.shape[0]
    pixels = x.numel() // (b * c)
    block_c = triton.next_power_of_2(c)
    if block_c > 1024:
        return None

    if x.device.type == "npu":
        block_p = max(8, min(64, 8192 // block_c))
    else:
        block_p = 64 if block_c <= 128 else (32 if block_c <= 256 else 16)

    gamma_flat = gamma.reshape(-1)
    if gamma_flat.numel() != c or gamma_flat.device != x.device or gamma_flat.dtype != x.dtype:
        return None
    gamma_flat = gamma_flat.contiguous()

    has_bias = isinstance(bias, torch.Tensor)
    if has_bias:
        bias_flat = bias.reshape(-1)
        if bias_flat.numel() != c or bias_flat.device != x.device or bias_flat.dtype != x.dtype:
            return None
        bias_flat = bias_flat.contiguous()
    else:
        if bias != 0.0:
            return None
        bias_flat = gamma_flat

    out = torch.empty_like(x)
    total_tasks = b * triton.cdiv(pixels, block_p)
    grid = (min(_get_grid_cap(x.device), total_tasks),)
    _wan_rms_norm_kernel[grid](
        x,
        gamma_flat,
        bias_flat,
        out,
        b,
        pixels,
        float(scale),
        C=c,
        BLOCK_C=block_c,
        BLOCK_P=block_p,
        HAS_BIAS=has_bias,
        ACT_SILU=silu,
    )
    return out


@dataclass
class DecoderOutput:
    sample: torch.Tensor


class AvgDown3D(nn.Module):
    def __init__(self, in_channels, out_channels, factor_t, factor_s=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = self.factor_t * self.factor_s * self.factor_s
        assert in_channels * self.factor % out_channels == 0
        self.group_size = in_channels * self.factor // out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
        x = F.pad(x, (0, 0, 0, 0, pad_t, 0))
        b, c, t, h, w = x.shape
        x = x.view(
            b,
            c,
            t // self.factor_t,
            self.factor_t,
            h // self.factor_s,
            self.factor_s,
            w // self.factor_s,
            self.factor_s,
        )
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        x = x.view(b, c * self.factor, t // self.factor_t, h // self.factor_s, w // self.factor_s)
        x = x.view(b, self.out_channels, self.group_size, t // self.factor_t, h // self.factor_s, w // self.factor_s)
        return x.mean(dim=2)


class WanCausalConv3d(nn.Conv3d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._padding = (self.padding[2], self.padding[2], self.padding[1], self.padding[1], 2 * self.padding[0], 0)
        # Keep spatial zero-padding native in nn.Conv3d; only temporal causal padding needs F.pad.
        self.padding = (0, self.padding[1], self.padding[2])

    def forward(self, x, cache_x=None):
        pad_t = self._padding[4]
        if cache_x is not None and pad_t > 0:
            cache_x = cache_x.to(x.device)
            x = torch.cat([cache_x, x], dim=2)
            pad_t -= cache_x.shape[2]
        if pad_t > 0:
            x = F.pad(x, (0, 0, 0, 0, pad_t, 0))
        return super().forward(x)


class WanRMSNorm(nn.Module):
    def __init__(self, dim: int, channel_first: bool = True, images: bool = True, bias: bool = False):
        super().__init__()
        broadcastable_dims = (1, 1, 1) if not images else (1, 1)
        shape = (dim, *broadcastable_dims) if channel_first else (dim,)
        self.channel_first = channel_first
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else 0.0

    def forward(self, x):
        if self.channel_first:
            fused = _try_fused_wan_rmsnorm(x, self.gamma, self.bias, scale=self.scale, silu=False)
            if fused is not None:
                return fused
        needs_fp32 = x.dtype in (torch.float16, torch.bfloat16) or any(t in str(x.dtype) for t in ("float4_", "float8_"))
        normalized = F.normalize(x.float() if needs_fp32 else x, dim=(1 if self.channel_first else -1)).to(x.dtype)
        return normalized * self.scale * self.gamma + self.bias

    def forward_silu(self, x):
        if self.channel_first:
            fused = _try_fused_wan_rmsnorm(x, self.gamma, self.bias, scale=self.scale, silu=True)
            if fused is not None:
                return fused
        return F.silu(self.forward(x))


class WanUpsample(nn.Upsample):
    def forward(self, x):
        return super().forward(x.float()).type_as(x)


class DupUp3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, factor_t, factor_s=1):
        super().__init__()
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = self.factor_t * self.factor_s * self.factor_s
        assert out_channels * self.factor % in_channels == 0
        self.repeats = out_channels * self.factor // in_channels

    def forward(self, x: torch.Tensor, first_chunk=False) -> torch.Tensor:
        x = x.repeat_interleave(self.repeats, dim=1)
        x = x.view(
            x.size(0),
            self.out_channels,
            self.factor_t,
            self.factor_s,
            self.factor_s,
            x.size(2),
            x.size(3),
            x.size(4),
        )
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        x = x.view(x.size(0), self.out_channels, x.size(2) * self.factor_t, x.size(4) * self.factor_s, x.size(6) * self.factor_s)
        if first_chunk:
            x = x[:, :, self.factor_t - 1 :, :, :]
        return x


class WanResample(nn.Module):
    def __init__(self, dim: int, mode: str, upsample_out_dim: int | None = None):
        super().__init__()
        self.mode = mode
        if upsample_out_dim is None:
            upsample_out_dim = dim // 2
        if mode == "upsample2d":
            self.resample = nn.Sequential(WanUpsample(scale_factor=(2.0, 2.0), mode="nearest-exact"), nn.Conv2d(dim, upsample_out_dim, 3, padding=1))
        elif mode == "upsample3d":
            self.resample = nn.Sequential(WanUpsample(scale_factor=(2.0, 2.0), mode="nearest-exact"), nn.Conv2d(dim, upsample_out_dim, 3, padding=1))
            self.time_conv = WanCausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
        elif mode == "downsample2d":
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
        elif mode == "downsample3d":
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
            self.time_conv = WanCausalConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))
        else:
            self.resample = nn.Identity()

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        b, c, t, h, w = x.size()
        if self.mode == "upsample3d" and feat_cache is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = "Rep"
                feat_idx[0] += 1
            else:
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None and feat_cache[idx] != "Rep":
                    cache_x = torch.cat([feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
                if cache_x.shape[2] < 2 and feat_cache[idx] == "Rep":
                    cache_x = torch.cat([torch.zeros_like(cache_x).to(cache_x.device), cache_x], dim=2)
                x = self.time_conv(x) if feat_cache[idx] == "Rep" else self.time_conv(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
                x = x.reshape(b, 2, c, t, h, w)
                x = torch.stack((x[:, 0], x[:, 1]), 3).reshape(b, c, t * 2, h, w)
        t = x.shape[2]
        x = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        x = self.resample(x)
        x = x.view(b, t, x.size(1), x.size(2), x.size(3)).permute(0, 2, 1, 3, 4)
        if self.mode == "downsample3d" and feat_cache is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = x.clone()
                feat_idx[0] += 1
            else:
                cache_x = x[:, :, -1:, :, :].clone()
                x = self.time_conv(torch.cat([feat_cache[idx][:, :, -1:, :, :], x], dim=2))
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
        return x


class WanResidualBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = WanRMSNorm(in_dim, images=False)
        self.conv1 = WanCausalConv3d(in_dim, out_dim, 3, padding=1)
        self.norm2 = WanRMSNorm(out_dim, images=False)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = WanCausalConv3d(out_dim, out_dim, 3, padding=1)
        self.conv_shortcut = WanCausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        h = self.conv_shortcut(x)
        x = self.norm1.forward_silu(x)
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat([feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)
        x = self.dropout(self.norm2.forward_silu(x))
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat([feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
            x = self.conv2(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv2(x)
        if not torch.is_grad_enabled() and not torch.compiler.is_compiling() and x.dtype == h.dtype:
            x.add_(h)
            return x
        return x + h


class WanAttentionBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = WanRMSNorm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        identity = x
        b, c, t, h, w = x.size()
        x = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        x = self.norm(x)
        q, k, v = self.to_qkv(x).reshape(b * t, 1, c * 3, -1).permute(0, 1, 3, 2).contiguous().chunk(3, dim=-1)
        x = F.scaled_dot_product_attention(q, k, v)
        x = x.squeeze(1).permute(0, 2, 1).reshape(b * t, c, h, w)
        x = self.proj(x)
        x = x.view(b, t, c, h, w).permute(0, 2, 1, 3, 4)
        return x + identity


class WanMidBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.resnets = nn.ModuleList([WanResidualBlock(dim, dim, dropout), WanResidualBlock(dim, dim, dropout)])
        self.attentions = nn.ModuleList([WanAttentionBlock(dim)])

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        x = self.resnets[0](x, feat_cache=feat_cache, feat_idx=feat_idx)
        x = self.attentions[0](x)
        x = self.resnets[1](x, feat_cache=feat_cache, feat_idx=feat_idx)
        return x


class WanResidualDownBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float, num_res_blocks: int, temperal_downsample=False, down_flag=False):
        super().__init__()
        self.avg_shortcut = AvgDown3D(
            in_dim,
            out_dim,
            factor_t=2 if temperal_downsample else 1,
            factor_s=2 if down_flag else 1,
        )
        resnets = []
        current_dim = in_dim
        for _ in range(num_res_blocks):
            resnets.append(WanResidualBlock(current_dim, out_dim, dropout))
            current_dim = out_dim
        self.resnets = nn.ModuleList(resnets)
        self.downsampler = None
        if down_flag:
            mode = "downsample3d" if temperal_downsample else "downsample2d"
            self.downsampler = WanResample(out_dim, mode=mode)

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        x_copy = x
        for resnet in self.resnets:
            x = resnet(x, feat_cache=feat_cache, feat_idx=feat_idx)
        if self.downsampler is not None:
            x = self.downsampler(x, feat_cache=feat_cache, feat_idx=feat_idx)
        shortcut = self.avg_shortcut(x_copy)
        if not torch.is_grad_enabled() and not torch.compiler.is_compiling() and x.dtype == shortcut.dtype and x is not x_copy:
            x.add_(shortcut)
            return x
        return x + shortcut


class WanEncoder3d(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        dim=128,
        z_dim=4,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        temperal_downsample=[True, True, False],
        dropout=0.0,
        is_residual: bool = False,
    ):
        super().__init__()
        dims = [dim * u for u in [1] + dim_mult]
        self.conv_in = WanCausalConv3d(in_channels, dims[0], 3, padding=1)
        self.down_blocks = nn.ModuleList([])
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            if not is_residual:
                raise NotImplementedError("Cosmos3 VAE wrapper currently expects the Wan2.2 residual encoder.")
            self.down_blocks.append(
                WanResidualDownBlock(
                    in_dim,
                    out_dim,
                    dropout,
                    num_res_blocks,
                    temperal_downsample=temperal_downsample[i] if i != len(dim_mult) - 1 else False,
                    down_flag=i != len(dim_mult) - 1,
                )
            )
        self.mid_block = WanMidBlock(out_dim, dropout)
        self.norm_out = WanRMSNorm(out_dim, images=False)
        self.conv_out = WanCausalConv3d(out_dim, z_dim, 3, padding=1)

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat([feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
            x = self.conv_in(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv_in(x)
        for layer in self.down_blocks:
            x = layer(x, feat_cache=feat_cache, feat_idx=feat_idx)
        x = self.mid_block(x, feat_cache=feat_cache, feat_idx=feat_idx)
        x = self.norm_out.forward_silu(x)
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat([feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
            x = self.conv_out(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv_out(x)
        return x


class WanResidualUpBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_res_blocks: int, dropout: float = 0.0, temperal_upsample: bool = False, up_flag: bool = False):
        super().__init__()
        self.avg_shortcut = DupUp3D(in_dim, out_dim, factor_t=2 if temperal_upsample else 1, factor_s=2) if up_flag else None
        resnets = []
        current_dim = in_dim
        for _ in range(num_res_blocks + 1):
            resnets.append(WanResidualBlock(current_dim, out_dim, dropout))
            current_dim = out_dim
        self.resnets = nn.ModuleList(resnets)
        self.upsampler = WanResample(out_dim, "upsample3d" if temperal_upsample else "upsample2d", upsample_out_dim=out_dim) if up_flag else None

    def forward(self, x, feat_cache=None, feat_idx=[0], first_chunk=False):
        x_copy = x
        for resnet in self.resnets:
            x = resnet(x, feat_cache=feat_cache, feat_idx=feat_idx)
        if self.upsampler is not None:
            x = self.upsampler(x, feat_cache=feat_cache, feat_idx=feat_idx)
        if self.avg_shortcut is not None:
            shortcut = self.avg_shortcut(x_copy, first_chunk=first_chunk)
            if not torch.is_grad_enabled() and not torch.compiler.is_compiling() and x.dtype == shortcut.dtype and x is not x_copy:
                x.add_(shortcut)
            else:
                x = x + shortcut
        return x


class WanDecoder3d(nn.Module):
    def __init__(
        self,
        dim=128,
        z_dim=4,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        temperal_upsample=[False, True, True],
        dropout=0.0,
        out_channels: int = 3,
        is_residual: bool = False,
    ):
        super().__init__()
        dims = [dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
        self.conv_in = WanCausalConv3d(z_dim, dims[0], 3, padding=1)
        self.mid_block = WanMidBlock(dims[0], dropout)
        self.up_blocks = nn.ModuleList([])
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            up_flag = i != len(dim_mult) - 1
            if is_residual:
                up_block = WanResidualUpBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    num_res_blocks=num_res_blocks,
                    dropout=dropout,
                    temperal_upsample=temperal_upsample[i] if up_flag else False,
                    up_flag=up_flag,
                )
            else:
                raise NotImplementedError("Cosmos3 VAE wrapper currently expects the Wan2.2 residual decoder.")
            self.up_blocks.append(up_block)
        self.norm_out = WanRMSNorm(out_dim, images=False)
        self.conv_out = WanCausalConv3d(out_dim, out_channels, 3, padding=1)

    def forward(self, x, feat_cache=None, feat_idx=[0], first_chunk=False):
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat([feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
            x = self.conv_in(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv_in(x)
        x = self.mid_block(x, feat_cache=feat_cache, feat_idx=feat_idx)
        for up_block in self.up_blocks:
            x = up_block(x, feat_cache=feat_cache, feat_idx=feat_idx, first_chunk=first_chunk)
        x = self.norm_out.forward_silu(x)
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat([feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
            x = self.conv_out(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv_out(x)
        return x


def patchify(x, patch_size):
    if patch_size == 1:
        return x
    batch_size, channels, frames, height, width = x.shape
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError(f"Height ({height}) and width ({width}) must be divisible by patch_size ({patch_size})")
    x = x.view(batch_size, channels, frames, height // patch_size, patch_size, width // patch_size, patch_size)
    x = x.permute(0, 1, 6, 4, 2, 3, 5).contiguous()
    return x.view(batch_size, channels * patch_size * patch_size, frames, height // patch_size, width // patch_size)


def unpatchify(x, patch_size):
    if patch_size == 1:
        return x
    batch_size, c_patches, frames, height, width = x.shape
    channels = c_patches // (patch_size * patch_size)
    x = x.view(batch_size, channels, patch_size, patch_size, frames, height, width)
    x = x.permute(0, 1, 4, 5, 3, 6, 2).contiguous()
    return x.view(batch_size, channels, frames, height * patch_size, width * patch_size)


class AutoencoderKLWanDecodeOnly(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.z_dim = config["z_dim"]
        self.patch_size = config.get("patch_size")
        self.post_quant_conv = WanCausalConv3d(self.z_dim, self.z_dim, 1)
        self.decoder = WanDecoder3d(
            dim=config.get("decoder_base_dim", config["base_dim"]),
            z_dim=self.z_dim,
            dim_mult=config["dim_mult"],
            num_res_blocks=config["num_res_blocks"],
            temperal_upsample=list(config["temperal_downsample"])[::-1],
            dropout=config.get("dropout", 0.0),
            out_channels=config["out_channels"],
            is_residual=config.get("is_residual", False),
        )
        self._conv_num = sum(isinstance(m, WanCausalConv3d) for m in self.decoder.modules())
        self.clear_cache()

    def clear_cache(self):
        self._conv_idx = [0]
        self._feat_map = [None] * self._conv_num

    def decode(self, z: torch.Tensor, return_dict: bool = True):
        _, _, num_frame, _, _ = z.shape
        self.clear_cache()
        x = self.post_quant_conv(z)
        chunks = []
        for i in range(num_frame):
            self._conv_idx = [0]
            chunks.append(
                self.decoder(
                    x[:, :, i : i + 1],
                    feat_cache=self._feat_map,
                    feat_idx=self._conv_idx,
                    first_chunk=(i == 0),
                )
            )
        out = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=2)
        if self.patch_size is not None:
            out = unpatchify(out, self.patch_size)
        out = torch.clamp(out, min=-1.0, max=1.0)
        self.clear_cache()
        if not return_dict:
            return (out,)
        return DecoderOutput(sample=out)


class AutoencoderKLWan(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.z_dim = config["z_dim"]
        self.patch_size = config.get("patch_size")
        self.encoder = WanEncoder3d(
            in_channels=config["in_channels"],
            dim=config["base_dim"],
            z_dim=self.z_dim * 2,
            dim_mult=config["dim_mult"],
            num_res_blocks=config["num_res_blocks"],
            temperal_downsample=config["temperal_downsample"],
            dropout=config.get("dropout", 0.0),
            is_residual=config.get("is_residual", False),
        )
        self.quant_conv = WanCausalConv3d(self.z_dim * 2, self.z_dim * 2, 1)
        self.post_quant_conv = WanCausalConv3d(self.z_dim, self.z_dim, 1)
        self.decoder = WanDecoder3d(
            dim=config.get("decoder_base_dim", config["base_dim"]),
            z_dim=self.z_dim,
            dim_mult=config["dim_mult"],
            num_res_blocks=config["num_res_blocks"],
            temperal_upsample=list(config["temperal_downsample"])[::-1],
            dropout=config.get("dropout", 0.0),
            out_channels=config["out_channels"],
            is_residual=config.get("is_residual", False),
        )
        self._enc_conv_num = sum(isinstance(m, WanCausalConv3d) for m in self.encoder.modules())
        self._conv_num = sum(isinstance(m, WanCausalConv3d) for m in self.decoder.modules())
        self.clear_cache()

    def clear_cache(self):
        self._enc_conv_idx = [0]
        self._enc_feat_map = [None] * self._enc_conv_num
        self._conv_idx = [0]
        self._feat_map = [None] * self._conv_num

    def _encode(self, x: torch.Tensor):
        _, _, num_frame, _, _ = x.shape
        self.clear_cache()
        if self.patch_size is not None:
            x = patchify(x, patch_size=self.patch_size)

        iter_ = 1 + (num_frame - 1) // 4
        chunks = []
        for i in range(iter_):
            self._enc_conv_idx = [0]
            if i == 0:
                encoded = self.encoder(x[:, :, :1], feat_cache=self._enc_feat_map, feat_idx=self._enc_conv_idx)
            else:
                encoded = self.encoder(x[:, :, 1 + 4 * (i - 1) : 1 + 4 * i], feat_cache=self._enc_feat_map, feat_idx=self._enc_conv_idx)
            chunks.append(encoded)
        out = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=2)
        encoded = self.quant_conv(out)
        self.clear_cache()
        return encoded

    def encode(self, x: torch.Tensor):
        moments = self._encode(x)
        mean, _ = torch.chunk(moments, 2, dim=1)
        return mean

    def decode(self, z: torch.Tensor, return_dict: bool = True):
        _, _, num_frame, _, _ = z.shape
        self.clear_cache()
        x = self.post_quant_conv(z)
        chunks = []
        for i in range(num_frame):
            self._conv_idx = [0]
            chunks.append(
                self.decoder(
                    x[:, :, i : i + 1],
                    feat_cache=self._feat_map,
                    feat_idx=self._conv_idx,
                    first_chunk=(i == 0),
                )
            )
        out = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=2)
        if self.patch_size is not None:
            out = unpatchify(out, self.patch_size)
        out = torch.clamp(out, min=-1.0, max=1.0)
        self.clear_cache()
        if not return_dict:
            return (out,)
        return DecoderOutput(sample=out)


class Cosmos3WanVAE:
    def __init__(self, config):
        self.config = config
        self.cpu_offload = config.get("vae_cpu_offload", config.get("cpu_offload", False))
        self.device = torch.device("cpu") if self.cpu_offload else torch.device(AI_DEVICE)
        self.dtype = GET_DTYPE()
        self.load()

    def load(self):
        vae_path = self.config.get("vae_path", os.path.join(self.config["model_path"], "vae"))
        with open(os.path.join(vae_path, "config.json"), "r") as f:
            self.vae_config = json.load(f)
        encoder_tasks = {"i2v", "i2av", "i2va", "v2av"}
        self.load_encoder = self.config.get("task") in encoder_tasks or self.config.get("cosmos3_load_vae_encoder", False)
        model_cls = AutoencoderKLWan if self.load_encoder else AutoencoderKLWanDecodeOnly
        self.model = model_cls(self.vae_config).to(self.device).to(self.dtype)
        weight_path = os.path.join(vae_path, "diffusion_pytorch_model.safetensors")
        prefixes = ("decoder.", "post_quant_conv.")
        if self.load_encoder:
            prefixes = prefixes + ("encoder.", "quant_conv.")
        state = {}
        with safe_open(weight_path, framework="pt", device=str(self.device)) as f:
            for key in f.keys():
                if not key.startswith(prefixes):
                    continue
                tensor = f.get_tensor(key)
                if tensor.is_floating_point():
                    tensor = tensor.to(dtype=self.dtype)
                state[key] = tensor
        self.model.load_state_dict(state, strict=False)
        self.model.eval().requires_grad_(False)
        self.latents_mean = torch.tensor(self.vae_config["latents_mean"], dtype=self.dtype).view(1, -1, 1, 1, 1)
        self.latents_std = torch.tensor(self.vae_config["latents_std"], dtype=self.dtype).view(1, -1, 1, 1, 1)

    @staticmethod
    def _to_pil_frames(video: torch.Tensor):
        frames = video[0].permute(1, 0, 2, 3)
        frames = (frames / 2 + 0.5).clamp(0, 1)
        frames = frames.detach().cpu().float().permute(0, 2, 3, 1).numpy()
        return [Image.fromarray((frame * 255.0).round().astype(np.uint8)) for frame in frames]

    @torch.no_grad()
    def encode(self, video: torch.Tensor):
        if not self.load_encoder:
            raise RuntimeError("Cosmos3WanVAE was loaded without encoder. Use a condition task or set cosmos3_load_vae_encoder=True.")
        if self.cpu_offload:
            self.model.to(torch.device(AI_DEVICE))
        video = video.to(device=next(self.model.parameters()).device, dtype=self.dtype)
        raw_mu = self.model.encode(video)
        mean = self.latents_mean.to(raw_mu.device)
        std = self.latents_std.to(raw_mu.device)
        latents = ((raw_mu - mean) / std).to(video.dtype)
        if self.cpu_offload:
            latents = latents.to(AI_DEVICE)
            self.model.to(torch.device("cpu"))
            torch_device_module.empty_cache()
            gc.collect()
        return latents

    @torch.no_grad()
    def decode(self, latents, input_info):
        save_tensor = input_info.task == "t2i" and bool(input_info.save_result_path) and not input_info.return_result_tensor
        if self.cpu_offload:
            self.model.to(torch.device(AI_DEVICE))
        latents = latents.to(device=next(self.model.parameters()).device, dtype=self.dtype)
        mean = self.latents_mean.to(latents.device)
        std = self.latents_std.to(latents.device)
        z_raw = latents * std + mean
        decoded = self.model.decode(z_raw).sample
        if self.cpu_offload:
            decoded = decoded.float() if save_tensor else decoded.cpu().float()
            self.model.to(torch.device("cpu"))
            torch_device_module.empty_cache()
            gc.collect()
        if input_info.return_result_tensor:
            return (decoded / 2 + 0.5).clamp(0, 1)
        if save_tensor:
            frames = (decoded[0] / 2 + 0.5).clamp(0, 1).permute(1, 0, 2, 3)
            return list(frames)
        return self._to_pil_frames(decoded)
