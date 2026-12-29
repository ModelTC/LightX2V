# SPDX-License-Identifier: Apache-2.0
"""Fused one-pass Triton channel-first RMSNorm (+ optional SiLU) for Wan VAEs."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - host dependent
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

# Plain row-major ACL formats: NCHW (0), ND (2), NCDHW (30).
_PLAIN_NPU_FORMATS = (0, 2, 30)
_GRID_CAP_CACHE: dict[tuple[str, int], int] = {}


if _TRITON_AVAILABLE:

    @triton.jit
    def _wan_channel_rmsnorm_act_kernel(
        x_ptr,
        gamma_ptr,
        bias_ptr,
        y_ptr,
        num_slices,
        pixels,
        scale,
        eps,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_P: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        ACT_SILU: tl.constexpr,
        USE_L2_NORM: tl.constexpr,
    ):
        """Channel-first RMSNorm + optional SiLU on contiguous ``(B, C, ...)`` tensors."""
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

        g = tl.load(gamma_ptr + offs_c, mask=c_mask, other=0.0).to(tl.float32)
        if USE_L2_NORM:
            g = g * scale
        if HAS_BIAS:
            b = tl.load(bias_ptr + offs_c, mask=c_mask, other=0.0).to(tl.float32)

        for task in range(pid, total_tasks, nprogs):
            s = task // p_blocks
            pb = task % p_blocks
            p_idx = pb * BLOCK_P + offs_p
            p_mask = p_idx < pixels
            m = c_mask[:, None] & p_mask[None, :]
            base = s * c_pixels + offs_c[:, None] * pixels + p_idx[None, :]
            x = tl.load(x_ptr + base, mask=m, other=0.0).to(tl.float32)
            sum_sq = tl.sum(x * x, axis=0)
            if USE_L2_NORM:
                inv = tl.rsqrt(tl.maximum(sum_sq, 1e-24))
            else:
                inv = tl.rsqrt(sum_sq * (1.0 / C) + eps)
            val = x * inv[None, :] * g[:, None]
            if HAS_BIAS:
                val = val + b[:, None]
            val = val.to(y_ptr.dtype.element_ty)
            if ACT_SILU:
                vf = val.to(tl.float32)
                val = (vf / (1.0 + tl.exp(-vf))).to(y_ptr.dtype.element_ty)
            tl.store(y_ptr + base, val, mask=m)


def _get_grid_cap(device: torch.device) -> int:
    idx = device.index if device.index is not None else 0
    key = (device.type, idx)
    cached = _GRID_CAP_CACHE.get(key)
    if cached is not None:
        return cached
    cap = 48
    if device.type == "cuda":
        cap = max(1, torch.cuda.get_device_properties(idx).multi_processor_count * 4)
    elif device.type == "npu":
        try:
            props = triton.runtime.driver.active.utils.get_device_properties(idx)
            cap = max(1, int(props.get("num_vectorcore", 48)))
        except Exception:
            cap = 48
    _GRID_CAP_CACHE[key] = cap
    return cap


def _is_plain_npu_layout(x: torch.Tensor) -> bool:
    try:
        import torch_npu

        return int(torch_npu.get_npu_format(x)) in _PLAIN_NPU_FORMATS
    except Exception:
        return False


def try_fused_wan_rmsnorm(
    x: torch.Tensor,
    gamma: torch.Tensor,
    bias: torch.Tensor | float,
    *,
    scale: float,
    l2_norm: bool,
    eps: float = 1e-6,
    silu: bool = False,
) -> torch.Tensor | None:
    """Run fused Triton channel-first RMSNorm (+ optional SiLU) when safe, else return None."""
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

    if gamma.device != x.device or gamma.dtype != x.dtype or gamma.numel() != c:
        return None

    has_bias = isinstance(bias, torch.Tensor)
    if has_bias:
        if bias.device != x.device or bias.dtype != x.dtype or bias.numel() != c:
            return None
    elif bias != 0.0:
        return None

    b = x.shape[0]
    pixels = x.numel() // (b * c)
    if pixels <= 0:
        return None

    block_c = triton.next_power_of_2(c)
    if x.device.type == "npu":
        block_p = max(8, min(64, 8192 // block_c))
    else:
        block_p = 64 if block_c <= 128 else (32 if block_c <= 256 else 16)

    g_flat = gamma.reshape(-1).contiguous()
    b_flat = bias.reshape(-1).contiguous() if has_bias else g_flat
    out = torch.empty_like(x)
    total_tasks = b * triton.cdiv(pixels, block_p)
    grid = (min(_get_grid_cap(x.device), total_tasks),)
    _wan_channel_rmsnorm_act_kernel[grid](
        x,
        g_flat,
        b_flat,
        out,
        b,
        pixels,
        float(scale),
        float(eps),
        C=c,
        BLOCK_C=block_c,
        BLOCK_P=block_p,
        HAS_BIAS=has_bias,
        ACT_SILU=silu,
        USE_L2_NORM=l2_norm,
    )
    return out
