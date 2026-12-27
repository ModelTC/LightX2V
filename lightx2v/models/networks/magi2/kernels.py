"""High-performance MAGI-2 CUDA/Triton/Gluon kernels and torch.compile custom ops."""

from __future__ import annotations

import os
from collections.abc import Sequence
from functools import lru_cache

import torch
import torch.distributed as dist
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.utils.weak import WeakTensorKeyDictionary

from lightx2v_platform.ops.mm import w8a8

from . import sage2_dispatch

try:
    from lightx2v_kernel_nvidia_triton.compat.gluon import tma_load, tma_store
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language.nvidia.hopper import (
        fence_async_shared,
        mbarrier,
        tma,
        warpgroup_mma,
        warpgroup_mma_wait,
    )
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

    _HAS_GLUON = True
except (ImportError, AttributeError):
    _HAS_GLUON = False

try:
    from flash_attn_interface import flash_attn_func as _fa3_func

    _HAS_FA3_INTERFACE = True
except ImportError:
    _fa3_func = None
    _HAS_FA3_INTERFACE = False

try:
    # Moore Threads MUSA: MATE ships an FA3-compatible attention with LSE return.
    from mate import flash_attn_varlen_func as _mate_fa_func

    _HAS_MATE_FA = True
except ImportError:
    _mate_fa_func = None
    _HAS_MATE_FA = False

try:
    # Moore Threads MUSA: MATE mubin blockwise FP8 dense SageAttention with LSE return.
    from mate import sage_attn_quantized as _mate_sage_attn_quantized

    _HAS_MATE_SAGE_FP8 = True
except ImportError:
    _mate_sage_attn_quantized = None
    _HAS_MATE_SAGE_FP8 = False

try:
    # Moore Threads MUSA: MATE grouped GEMM for ragged MoE experts (BF16 / FP8 K-major).
    from mate.gemm import ragged_m_moe_gemm_16bit as _mate_ragged_moe_gemm_16bit

    _HAS_MATE_MOE_GEMM = True
except ImportError:
    _mate_ragged_moe_gemm_16bit = None
    _HAS_MATE_MOE_GEMM = False

try:
    from mate.gemm import ragged_m_moe_gemm_8bit as _mate_ragged_moe_gemm_8bit

    _HAS_MATE_MOE_GEMM_8BIT = True
except ImportError:
    _mate_ragged_moe_gemm_8bit = None
    _HAS_MATE_MOE_GEMM_8BIT = False

try:
    from mate.deep_gemm import fp8_gemm_nt as _mate_fp8_gemm_nt

    _HAS_MATE_FP8_GEMM = True
except ImportError:
    _mate_fp8_gemm_nt = None
    _HAS_MATE_FP8_GEMM = False

try:
    from magi_attention.api import flex_flash_attn_func as _magi_flex_flash_attn_func

    _HAS_MAGI_FFA = True
except ImportError:
    _magi_flex_flash_attn_func = None
    _HAS_MAGI_FFA = False


_LOGGED_PATHS: set = set()


def _log_attn_path_once(path: str) -> None:
    if path not in _LOGGED_PATHS:
        _LOGGED_PATHS.add(path)
        from loguru import logger

        logger.info(f"[magi2] attention path: {path}")


SWIGLU7_ALPHA = 1.702
SWIGLU7_LIMIT = 7.0
ROUTE_NORM_EPS = 1e-12


# ---------------------------------------------------------------------------
# 1. Process Group & Runtime Cache Helpers
# ---------------------------------------------------------------------------

_PG_REGISTRY: dict[int, dist.ProcessGroup] = {}
_PG_TO_KEY: dict[int, int] = {}
_STAGING_BUFFER_CACHE: dict[tuple, torch.Tensor] = {}
_NUM_SMS_CACHE: dict[int, int] = {}
_TRITON_ALLOC_SET = False

_MODALITY_RUNS_CACHE = WeakTensorKeyDictionary()
_GATE_BF16X3_CACHE = WeakTensorKeyDictionary()
_W_PHI_PAD_CACHE = WeakTensorKeyDictionary()
_V2_MHC_W_PAD_CACHE = WeakTensorKeyDictionary()
_QKV_G_FUSED_CACHE = WeakTensorKeyDictionary()


def register_process_group(group: dist.ProcessGroup | None) -> int:
    """Register a ProcessGroup and return a stable integer key for custom_op args."""
    if group is None:
        return 0
    obj_id = id(group)
    if obj_id in _PG_TO_KEY:
        return _PG_TO_KEY[obj_id]
    key = len(_PG_REGISTRY) + 1
    _PG_REGISTRY[key] = group
    _PG_TO_KEY[obj_id] = key
    return key


def _get_process_group(key: int) -> dist.ProcessGroup | None:
    if key <= 0:
        return None
    return _PG_REGISTRY[key]



def _is_real_cuda(x) -> bool:
    dev = x.device if isinstance(x, torch.Tensor) else x
    return dev is not None and dev.type == "cuda"


def _is_supa(x) -> bool:
    dev = x.device if isinstance(x, torch.Tensor) else x
    return dev is not None and dev.type == "supa"


def _is_stream_capturing(x) -> bool:
    return _is_real_cuda(x) and torch.cuda.is_current_stream_capturing()


def _ensure_triton_allocator(device: torch.device) -> int:
    global _TRITON_ALLOC_SET
    if not _TRITON_ALLOC_SET:
        triton.set_allocator(lambda size, align, stream: torch.empty(size, device="cuda", dtype=torch.int8))
        _TRITON_ALLOC_SET = True
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _NUM_SMS_CACHE:
        _NUM_SMS_CACHE[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _NUM_SMS_CACHE[idx]


def _get_staging_buffer(key: tuple, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    buf = _STAGING_BUFFER_CACHE.get(key)
    needed = 1
    for s in shape:
        needed *= s
    if buf is None or buf.numel() < needed or buf.dtype != dtype or buf.device != device:
        _STAGING_BUFFER_CACHE.pop(key, None)
        del buf
        buf = torch.empty(needed, dtype=dtype, device=device)
        _STAGING_BUFFER_CACHE[key] = buf
    return buf[:needed].view(*shape)


def cached_modality_runs(modality_ids: torch.Tensor, *, host_ids: torch.Tensor | None = None) -> tuple[tuple[int, int, int], ...]:
    """Return cached `(start, count, modality_id)` contiguous segments for `modality_ids`."""
    runs = _MODALITY_RUNS_CACHE.get(modality_ids)
    if runs is not None:
        return runs
    ids = host_ids if host_ids is not None else modality_ids
    changes = (ids[1:] != ids[:-1]).nonzero().flatten() + 1
    edges = [0, *changes.tolist(), ids.numel()]
    runs = tuple((start, end - start, int(ids[start])) for start, end in zip(edges, edges[1:]) if end > start)
    _MODALITY_RUNS_CACHE[modality_ids] = runs
    return runs


def split_modality_ids(ids: torch.Tensor, chunk: int) -> tuple[torch.Tensor, ...]:
    """Project known modality boundaries into each MLP chunk without reading GPU data."""
    runs = cached_modality_runs(ids)
    views = ids.split(chunk)
    for index, view in enumerate(views):
        lo = index * chunk
        hi = lo + len(view)
        _MODALITY_RUNS_CACHE[view] = tuple((max(start, lo) - lo, min(start + n, hi) - max(start, lo), m) for start, n, m in runs if start < hi and start + n > lo)
    return views


def clear_magi2_runtime_caches() -> None:
    """Release cached staging buffers, fused weight copies, and tensor metadata caches."""
    sage2_dispatch.clear_sessions()
    _STAGING_BUFFER_CACHE.clear()
    _QKV_G_FUSED_CACHE.clear()
    _W_PHI_PAD_CACHE.clear()
    _V2_MHC_W_PAD_CACHE.clear()
    _GATE_BF16X3_CACHE.clear()
    _MODALITY_RUNS_CACHE.clear()


# ---------------------------------------------------------------------------
# 2. Modality Linear & SwiGLU7
# ---------------------------------------------------------------------------


@triton.jit
def _swiglu7_interleaved_kernel(x_ptr, out_ptr, n_pairs, alpha, limit, BLOCK_P: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    p_offs = pid * BLOCK_P + tl.arange(0, BLOCK_P)
    p_mask = p_offs < n_pairs
    e_offs = pid * (2 * BLOCK_P) + tl.arange(0, 2 * BLOCK_P)
    e_mask = e_offs < (2 * n_pairs)
    raw = tl.load(x_ptr + e_offs, mask=e_mask, other=0.0)
    g, u = tl.split(tl.reshape(raw, (BLOCK_P, 2)))
    g = tl.minimum(g.to(tl.float32), limit)
    u = tl.minimum(tl.maximum(u.to(tl.float32), -limit), limit)
    val = g * tl.sigmoid(alpha * g) * (u + 1.0)
    tl.store(out_ptr + p_offs, val.to(out_ptr.dtype.element_ty), mask=p_mask)


@torch.library.custom_op("lightx2v::magi2_swiglu7_interleaved", mutates_args=())
def magi2_swiglu7_interleaved_op(x: torch.Tensor) -> torch.Tensor:
    if not _is_real_cuda(x) or x.numel() == 0:
        if x.device.type == "supa" and x.dtype == torch.bfloat16 and x.numel() > 0:
            xv = x.view(*x.shape[:-1], -1, 2)
            gate = xv[..., 0].clamp(max=SWIGLU7_LIMIT)
            up = xv[..., 1].clamp(min=-SWIGLU7_LIMIT, max=SWIGLU7_LIMIT)
            return gate * torch.sigmoid(gate * SWIGLU7_ALPHA) * (up + 1.0)
        dtype = x.dtype
        xf = x.float()
        gate, up = xf[..., ::2], xf[..., 1::2]
        gate = gate.clamp(max=SWIGLU7_LIMIT)
        up = up.clamp(min=-SWIGLU7_LIMIT, max=SWIGLU7_LIMIT)
        return (gate * torch.sigmoid(SWIGLU7_ALPHA * gate) * (up + 1.0)).to(dtype)
    if not x.is_contiguous():
        x = x.contiguous()
    out_shape = (*x.shape[:-1], x.shape[-1] // 2)
    out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
    n_pairs = out.numel()
    block_p = 1024
    _swiglu7_interleaved_kernel[(triton.cdiv(n_pairs, block_p),)](
        x,
        out,
        n_pairs,
        alpha=SWIGLU7_ALPHA,
        limit=SWIGLU7_LIMIT,
        BLOCK_P=block_p,
        num_warps=4,
    )
    return out


@magi2_swiglu7_interleaved_op.register_fake
def _magi2_swiglu7_interleaved_fake(x: torch.Tensor) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], x.shape[-1] // 2))


def swiglu7_interleaved(x: torch.Tensor) -> torch.Tensor:
    """Apply clamped interleaved SwiGLU activation."""
    return magi2_swiglu7_interleaved_op(x)


# ---------------------------------------------------------------------------
# 2b. Blockwise FP8 (1x128 activation / 128x128 weight) Triton & MATE Kernels
# ---------------------------------------------------------------------------

_FP8_E4M3_MAX = 448.0


@triton.jit
def _quant_act_fp8_1x128_kernel(x_ptr, q_ptr, s_ptr, M, K: tl.constexpr, BLOCK_M: tl.constexpr):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_g = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_g * 128 + tl.arange(0, 128)
    mask_m = offs_m < M
    x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-12)
    scale = amax / 448.0
    q = tl.clamp(x / scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
    tl.store(q_ptr + offs_m[:, None] * K + offs_k[None, :], q, mask=mask_m[:, None])
    tl.store(s_ptr + offs_m * (K // 128) + pid_g, scale, mask=mask_m)


@triton.jit
def _swiglu7_fp8_1x128_kernel(x_ptr, q_ptr, s_ptr, M, INTER: tl.constexpr, alpha, limit, BLOCK_M: tl.constexpr):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_g = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    offs_256 = pid_g * 256 + tl.arange(0, 256)
    raw = tl.load(x_ptr + offs_m[:, None] * (2 * INTER) + offs_256[None, :], mask=mask_m[:, None], other=0.0)
    g, u = tl.split(tl.reshape(raw, (BLOCK_M, 128, 2)))
    g = tl.minimum(g.to(tl.float32), limit)
    u = tl.minimum(tl.maximum(u.to(tl.float32), -limit), limit)
    val = g * tl.sigmoid(alpha * g) * (u + 1.0)
    amax = tl.maximum(tl.max(tl.abs(val), axis=1), 1e-12)
    scale = amax / 448.0
    q = tl.clamp(val / scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
    offs_128 = pid_g * 128 + tl.arange(0, 128)
    tl.store(q_ptr + offs_m[:, None] * INTER + offs_128[None, :], q, mask=mask_m[:, None])
    tl.store(s_ptr + offs_m * (INTER // 128) + pid_g, scale, mask=mask_m)


def quant_act_fp8_1x128(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic 1x128 per-group E4M3 activation quantization for 2D [M, K] tensors."""
    if not x.is_contiguous():
        x = x.contiguous()
    m, k = x.shape
    if k % 128 != 0:
        raise ValueError(f"1x128 FP8 quantization requires K divisible by 128, got K={k}")
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty((m, k // 128), dtype=torch.float32, device=x.device)
    if m == 0:
        return q, s
    if _is_real_cuda(x):
        bm = 16
        _quant_act_fp8_1x128_kernel[(triton.cdiv(m, bm), k // 128)](x, q, s, m, K=k, BLOCK_M=bm, num_warps=4)
        return q, s
    xv = x.float().view(m, k // 128, 128)
    scale = (xv.abs().amax(dim=-1).clamp(min=1e-12) / _FP8_E4M3_MAX).to(torch.float32)
    q = (xv / scale.unsqueeze(-1)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn).view(m, k)
    return q.contiguous(), scale.contiguous()


def swiglu7_fp8_1x128(gu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused interleaved SwiGLU7 + 1x128 E4M3 quantization for 2D [M, 2*INTER] tensors."""
    if not gu.is_contiguous():
        gu = gu.contiguous()
    m, two_inter = gu.shape
    inter = two_inter // 2
    if inter % 128 != 0:
        act = swiglu7_interleaved(gu)
        return quant_act_fp8_1x128(act)
    q = torch.empty((m, inter), dtype=torch.float8_e4m3fn, device=gu.device)
    s = torch.empty((m, inter // 128), dtype=torch.float32, device=gu.device)
    if m == 0:
        return q, s
    if _is_real_cuda(gu):
        bm = 16
        _swiglu7_fp8_1x128_kernel[(triton.cdiv(m, bm), inter // 128)](
            gu,
            q,
            s,
            m,
            INTER=inter,
            alpha=SWIGLU7_ALPHA,
            limit=SWIGLU7_LIMIT,
            BLOCK_M=bm,
            num_warps=4,
        )
        return q, s
    return quant_act_fp8_1x128(swiglu7_interleaved(gu))


def quantize_weight_fp8_128x128(w: torch.Tensor, *, expert_chunk: int = 128, row_chunk: int = 4096) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric 128x128 blockwise E4M3 quantization for 2D [N, K] or 3D [E, N, K] weights."""
    if w.ndim not in (2, 3):
        raise ValueError(f"128x128 FP8 weight quantization expects 2D or 3D tensor, got shape {tuple(w.shape)}")
    n, k = w.shape[-2], w.shape[-1]
    if n % 128 != 0 or k % 128 != 0:
        raise ValueError(f"128x128 FP8 weight quantization requires N, K divisible by 128, got {tuple(w.shape)}")
    if w.ndim == 3 and w.shape[0] > expert_chunk:
        e = w.shape[0]
        q_out = torch.empty((e, n, k), dtype=torch.float8_e4m3fn, device=w.device)
        s_out = torch.empty((e, n // 128, k // 128), dtype=torch.float32, device=w.device)
        for start in range(0, e, expert_chunk):
            end = min(start + expert_chunk, e)
            wb = w[start:end].float().view(end - start, n // 128, 128, k // 128, 128)
            amax = wb.abs().amax(dim=(2, 4)).clamp(min=1e-12)
            sc = (amax / _FP8_E4M3_MAX).to(torch.float32)
            q_out[start:end] = (wb / sc.unsqueeze(2).unsqueeze(4)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn).view(end - start, n, k)
            s_out[start:end] = sc
            del wb, amax, sc
        return q_out, s_out
    if w.ndim == 2 and n > row_chunk:
        q_out = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=w.device)
        s_out = torch.empty((n // 128, k // 128), dtype=torch.float32, device=w.device)
        for start in range(0, n, row_chunk):
            end = min(start + row_chunk, n)
            wb = w[start:end].float().view((end - start) // 128, 128, k // 128, 128)
            amax = wb.abs().amax(dim=(1, 3)).clamp(min=1e-12)
            sc = (amax / _FP8_E4M3_MAX).to(torch.float32)
            q_out[start:end] = (wb / sc.unsqueeze(1).unsqueeze(3)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn).view(end - start, k)
            s_out[start // 128 : end // 128] = sc
            del wb, amax, sc
        return q_out, s_out
    wb = w.float().view(*w.shape[:-2], n // 128, 128, k // 128, 128)
    amax = wb.abs().amax(dim=(-3, -1)).clamp(min=1e-12)
    scale = (amax / _FP8_E4M3_MAX).to(torch.float32)
    q = (wb / scale.unsqueeze(-2).unsqueeze(-1)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn).view(*w.shape)
    return q.contiguous(), scale.contiguous()


def _is_fp8_blockwise(weight: torch.Tensor, scale: torch.Tensor | None) -> bool:
    if scale is None or weight.dtype != torch.float8_e4m3fn:
        return False
    return scale.ndim == weight.ndim and weight.shape[-2] % 128 == 0 and weight.shape[-1] % 128 == 0 and scale.shape[-2] == weight.shape[-2] // 128 and scale.shape[-1] == weight.shape[-1] // 128


def _fp8_mate_gemm_prequant(
    xq: torch.Tensor,
    xs: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    out_dtype: torch.dtype,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if not _HAS_MATE_FP8_GEMM:
        raise RuntimeError("fp8-mate linear requires mate.deep_gemm.fp8_gemm_nt")
    m = xq.shape[0]
    n = weight.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=out_dtype, device=xq.device)
    if m == 0:
        return out
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    s_c = scale if scale.is_contiguous() else scale.contiguous()
    _mate_fp8_gemm_nt((xq, xs), (w_c, s_c), out, recipe=(1, 128, 128))
    return out


def fp8_mate_linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Blockwise W8A8 FP8 linear (1x128 act, 128x128 weight) via MATE DeepGEMM."""
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    if x2d.shape[0] == 0:
        return x.new_empty((*orig_shape[:-1], weight.shape[0]))
    xq, xs = quant_act_fp8_1x128(x2d)
    out = _fp8_mate_gemm_prequant(xq, xs, weight, scale, x.dtype)
    return out.view(*orig_shape[:-1], weight.shape[0])


def _modality_fp8_blockwise_gemm_prequant(
    xq: torch.Tensor,
    xs: torch.Tensor,
    weights: Sequence[torch.Tensor],
    scales: Sequence[torch.Tensor],
    modality_ids: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    runs = cached_modality_runs(modality_ids)
    if len(runs) == 1:
        m = runs[0][2]
        return _fp8_mate_gemm_prequant(xq, xs, weights[m], scales[m], out_dtype)
    out = torch.empty((xq.shape[0], weights[0].shape[0]), dtype=out_dtype, device=xq.device)
    for start, count, m in runs:
        end = start + count
        _fp8_mate_gemm_prequant(xq[start:end], xs[start:end], weights[m], scales[m], out_dtype, out=out[start:end])
    return out


@torch.library.custom_op("lightx2v::magi2_modality_fp8_blockwise_linear", mutates_args=())
def magi2_modality_fp8_blockwise_linear_op(
    x: torch.Tensor,
    weights: Sequence[torch.Tensor],
    scales: Sequence[torch.Tensor],
    modality_ids: torch.Tensor,
) -> torch.Tensor:
    if x.shape[0] == 0:
        return x.new_empty((0, weights[0].shape[0]))
    xq, xs = quant_act_fp8_1x128(x)
    return _modality_fp8_blockwise_gemm_prequant(xq, xs, weights, scales, modality_ids, x.dtype)


@magi2_modality_fp8_blockwise_linear_op.register_fake
def _magi2_modality_fp8_blockwise_linear_fake(
    x: torch.Tensor,
    weights: Sequence[torch.Tensor],
    scales: Sequence[torch.Tensor],
    modality_ids: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weights[0].shape[0]))


@triton.jit
def _swiglu7_fp8_kernel(src, dst, scales, width: tl.constexpr, alpha, limit, qmax: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    addr = row * width + col
    g = tl.load(src + 2 * addr, col < width, other=0.0).to(tl.float32)
    u = tl.load(src + 2 * addr + 1, col < width, other=0.0).to(tl.float32)
    g = tl.minimum(g, limit)
    val = g * tl.sigmoid(alpha * g) * (tl.clamp(u, -limit, limit) + 1.0)
    # Keep the existing BF16 rounding boundary without materializing a second tensor.
    val = val.to(src.dtype.element_ty).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(val), 0), 1e-8) / qmax
    tl.store(scales + row, scale)
    tl.store(dst + addr, tl.clamp(val / scale, -qmax, qmax), col < width)


def _shared_down(proj, weight, scale, qmax):
    if qmax is None or not _is_real_cuda(proj) or not proj.is_contiguous() or proj.size(1) > 16384:
        return _fp8_linear(swiglu7_interleaved(proj), weight, scale, qmax)
    from lightx2v.common.ops.mm.fp8_f16_accum import fp8_accum_gemm

    rows, width = proj.shape[0], proj.shape[1] // 2
    q = proj.new_empty((rows, width), dtype=torch.float8_e4m3fn)
    s = proj.new_empty((rows,), dtype=torch.float32)
    _swiglu7_fp8_kernel[(rows,)](proj, q, s, width, SWIGLU7_ALPHA, SWIGLU7_LIMIT, qmax, triton.next_power_of_2(width), num_warps=8)
    return fp8_accum_gemm()(q, weight, s, scale.float(), proj.dtype, None)


def _fp8_linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, activation_qmax: float | None) -> torch.Tensor:
    if activation_qmax is not None:
        from lightx2v.common.ops.mm.fp8_f16_accum import fp8_f16_accum_linear

        return fp8_f16_accum_linear(x, weight, scale, None, activation_qmax)

    return w8a8.fp8_linear(x, weight, scale)


@torch.library.custom_op("lightx2v::magi2_modality_fp8_linear", mutates_args=())
def magi2_modality_fp8_linear_op(x: torch.Tensor, weights: Sequence[torch.Tensor], scales: Sequence[torch.Tensor], modality_ids: torch.Tensor, activation_qmax: float | None = None) -> torch.Tensor:
    if len(weights) == 1:
        return _fp8_linear(x, weights[0], scales[0], activation_qmax)
    # Keep the data-dependent run boundaries out of the compiled block graph.
    runs = cached_modality_runs(modality_ids)
    if len(runs) == 1:
        m = runs[0][2]
        return _fp8_linear(x, weights[m], scales[m], activation_qmax)
    out = x.new_empty((x.shape[0], weights[0].shape[1]))
    for start, count, m in runs:
        out.narrow(0, start, count).copy_(_fp8_linear(x.narrow(0, start, count), weights[m], scales[m], activation_qmax))
    return out


@magi2_modality_fp8_linear_op.register_fake
def _magi2_modality_fp8_linear_fake(x: torch.Tensor, weights: Sequence[torch.Tensor], scales: Sequence[torch.Tensor], modality_ids: torch.Tensor, activation_qmax: float | None = None) -> torch.Tensor:
    return x.new_empty((x.shape[0], weights[0].shape[1]))


@torch.library.custom_op("lightx2v::magi2_modality_linear", mutates_args=())
def magi2_modality_linear_op(
    x: torch.Tensor,
    weights: Sequence[torch.Tensor],
    modality_ids: torch.Tensor,
) -> torch.Tensor:
    w0 = weights[0]
    if x.dtype != w0.dtype:
        x = x.to(w0.dtype)
    if len(weights) == 1:
        return torch.mm(x, w0)
    runs = cached_modality_runs(modality_ids)
    if len(runs) == 1:
        # Single-modality SP rank (e.g. ranks 0..6 in 10s SP8): zero-copy single GEMM.
        return torch.mm(x, weights[runs[0][2]])
    out = x.new_empty((*x.shape[:-1], w0.shape[1]))
    for start, count, modality in runs:
        torch.mm(x.narrow(0, start, count), weights[modality], out=out.narrow(0, start, count))
    return out


@magi2_modality_linear_op.register_fake
def _magi2_modality_linear_fake(
    x: torch.Tensor,
    weights: Sequence[torch.Tensor],
    modality_ids: torch.Tensor,
) -> torch.Tensor:
    w0 = weights[0]
    return x.new_empty((*x.shape[:-1], w0.shape[1]), dtype=w0.dtype)


# ---------------------------------------------------------------------------
# 3. Multi-Head MoE Router, Hopper Gluon / Blackwell MoE GEMMs & Overlapped 1D EP Op
# ---------------------------------------------------------------------------


def magi2_split_bf16x3(w: torch.Tensor) -> torch.Tensor:
    """Split FP32 weight [..] into BF16 [3, ..] such that w == hi + mid + lo to FP32 precision."""
    w = w.float()
    hi = w.bfloat16()
    r = w - hi.float()
    mid = r.bfloat16()
    lo = (r - mid.float()).bfloat16()
    return torch.stack([hi, mid, lo]).contiguous()


def get_gate_bf16x3(gate_fp32: torch.Tensor) -> torch.Tensor:
    """Return cached BF16x3 decomposition of an FP32 router gate parameter."""
    try:
        ver = gate_fp32._version
    except RuntimeError:
        ver = 0
    key = (gate_fp32.data_ptr(), ver, tuple(gate_fp32.shape), gate_fp32.device)
    # Offload overwrites slot weights. Capture the conversion itself on every replay.
    capturing = _is_stream_capturing(modality_ids)
    cached = _GATE_BF16X3_CACHE.get(gate_fp32)
    if not capturing and cached is not None and cached[0] == key:
        return cached[1]
    gate3 = magi2_split_bf16x3(gate_fp32)
    if not capturing:
        _GATE_BF16X3_CACHE[gate_fp32] = (key, gate3)
    return gate3


@triton.jit
def _route_tokens_kernel(
    tok_ptr,
    gate_ptr,
    bias_ptr,
    ids_ptr,
    w_ptr,
    cnt_ptr,
    rank_ptr,
    tokens,
    heads,
    route_scale,
    norm_eps,
    D: tl.constexpr,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
    NORM: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GSTRIDE: tl.constexpr,
):
    head = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64) * BT + tl.arange(0, BT)
    tmask = t < tokens
    e = tl.arange(0, E)
    dd = tl.arange(0, BD)
    acc = tl.zeros([BT, E], dtype=tl.float32)
    for d0 in tl.static_range(0, D, BD):
        x = tl.load(
            tok_ptr + (t[:, None] * heads + head) * D + d0 + dd[None, :],
            mask=tmask[:, None],
            other=0.0,
        )
        off = (head * E + e[None, :]) * D + d0 + dd[:, None]
        acc = tl.dot(x, tl.load(gate_ptr + off), acc)
        acc = tl.dot(x, tl.load(gate_ptr + GSTRIDE + off), acc)
        acc = tl.dot(x, tl.load(gate_ptr + 2 * GSTRIDE + off), acc)
    score = tl.sigmoid(acc)
    bias = tl.load(bias_ptr + head * E + e)
    biased = score + bias[None, :]
    kk = tl.arange(0, BLOCK_K)
    sel_ids = tl.zeros([BT, BLOCK_K], dtype=tl.int32)
    sel_w = tl.zeros([BT, BLOCK_K], dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        best = tl.max(biased, axis=1)
        idx = tl.min(tl.where(biased == best[:, None], e[None, :], E), axis=1)
        hit = e[None, :] == idx[:, None]
        wk = tl.sum(tl.where(hit, score, 0.0), axis=1)
        sel_ids = tl.where(kk[None, :] == k, idx[:, None], sel_ids)
        sel_w = tl.where(kk[None, :] == k, wk[:, None], sel_w)
        biased = tl.where(hit, float("-inf"), biased)
        rank = tl.atomic_add(cnt_ptr + head * E + idx, 1, mask=tmask, sem="relaxed")
        tl.store(rank_ptr + (t * heads + head) * TOP_K + k, rank, mask=tmask)
    if NORM:
        total = tl.sum(tl.abs(sel_w), axis=1)
        sel_w = sel_w / tl.maximum(total, norm_eps)[:, None]
    sel_w = sel_w * route_scale
    row = t * heads + head
    m = tmask[:, None] & (kk[None, :] < TOP_K)
    tl.store(
        ids_ptr + row[:, None] * TOP_K + kk[None, :],
        (sel_ids + (head * E).to(tl.int32)).to(ids_ptr.dtype.element_ty),
        mask=m,
    )
    tl.store(w_ptr + row[:, None] * TOP_K + kk[None, :], sel_w, mask=m)


def magi2_route_tokens(
    tokens: torch.Tensor,
    gate3: torch.Tensor,
    expert_bias: torch.Tensor,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    norm_eps: float = ROUTE_NORM_EPS,
    ids_dtype: torch.dtype = torch.int32,
):
    """Fused routing on tokens `[T, H, D]` bf16 and gate3 `[3, H*E, D]` bf16."""
    num_tokens, heads, dim = tokens.shape
    experts = gate3.shape[1] // heads
    tokens = tokens.contiguous()
    if tokens.dtype != torch.bfloat16 or not _is_real_cuda(tokens):
        return None
    if dim % 64 or experts < 16 or (experts & (experts - 1)):
        return None
    ids = torch.empty((num_tokens * heads, top_k), dtype=ids_dtype, device=tokens.device)
    weights = torch.empty((num_tokens * heads, top_k), dtype=torch.float32, device=tokens.device)
    counts = torch.zeros((heads * experts,), dtype=torch.int32, device=tokens.device)
    ranks = torch.empty((num_tokens * heads, top_k), dtype=torch.int32, device=tokens.device)
    bt = 64
    _route_tokens_kernel[(heads, triton.cdiv(num_tokens, bt))](
        tokens,
        gate3,
        expert_bias,
        ids,
        weights,
        counts,
        ranks,
        num_tokens,
        heads,
        route_scale,
        norm_eps,
        D=dim,
        E=experts,
        TOP_K=top_k,
        NORM=route_norm and top_k > 1,
        BT=bt,
        BD=64,
        BLOCK_K=triton.next_power_of_2(top_k),
        GSTRIDE=gate3[0].numel(),
        num_warps=8,
    )
    return ids, weights, ranks, counts


@triton.jit
def _align_scan_kernel(cnt_ptr, off_ptr, npp_ptr, E, BM: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.arange(0, BLOCK)
    c = tl.load(cnt_ptr + e, mask=e < E, other=0)
    p = (c + BM - 1) // BM * BM
    incl = tl.cumsum(p, 0)
    tl.store(off_ptr + e, incl - p, mask=e < E)
    tl.store(npp_ptr, tl.sum(p, 0))


@triton.jit
def _scatter_ranked_kernel(
    tok_ptr,
    ids_ptr,
    rank_ptr,
    off_ptr,
    a_ptr,
    pos_ptr,
    blk_e_ptr,
    n_rows,
    D: tl.constexpr,
    TOP_K: tl.constexpr,
    BM: tl.constexpr,
    R: tl.constexpr,
    tok_scale_ptr=None,
    a_scale_ptr=None,
    NVFP4_PACK: tl.constexpr = None,
):
    r = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    rm = r < n_rows
    d = tl.arange(0, D)
    x = tl.load(tok_ptr + r[:, None] * D + d[None, :], mask=rm[:, None])
    if NVFP4_PACK is not None:
        x, scale = NVFP4_PACK(x, R, D, 1.0)
    elif tok_scale_ptr is not None:
        scale = tl.load(tok_scale_ptr + r, mask=rm, other=0.0)
    WIDTH: tl.constexpr = D // 2 if NVFP4_PACK is not None else D
    for k in tl.static_range(TOP_K):
        e = tl.load(ids_ptr + r * TOP_K + k, mask=rm, other=0)
        rk = tl.load(rank_ptr + r * TOP_K + k, mask=rm, other=0)
        dest = tl.load(off_ptr + e, mask=rm, other=0) + rk
        row = dest.to(tl.int64)[:, None]
        tl.store(a_ptr + row * WIDTH + tl.arange(0, WIDTH)[None, :], x, mask=rm[:, None])
        if NVFP4_PACK is not None:
            tl.store(a_scale_ptr + row * (D // 16) + tl.arange(0, D // 16)[None, :], scale, mask=rm[:, None])
        elif tok_scale_ptr is not None:
            tl.store(a_scale_ptr + dest, scale, mask=rm)
        tl.store(pos_ptr + r * TOP_K + k, dest, mask=rm)
        tl.store(blk_e_ptr + dest // BM, e.to(tl.int32), mask=rm & (rk % BM == 0))


@triton.jit
def _combine_kernel(
    y_ptr,
    pos_ptr,
    w_ptr,
    out_ptr,
    D: tl.constexpr,
    TOP_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, D)
    acc = tl.zeros([D], dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        p = tl.load(pos_ptr + row * TOP_K + k).to(tl.int64)
        w = tl.load(w_ptr + row * TOP_K + k)
        acc += w * tl.load(y_ptr + p * D + d).to(tl.float32)
    tl.store(out_ptr + row * D + d, acc.to(out_ptr.dtype.element_ty))


@triton.jit
def _down_bf16_kernel(
    h_ptr,
    w_ptr,
    blk_e_ptr,
    npp_ptr,
    y_ptr,
    m_max,
    num_w_rows,
    NUM_SMS: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    start = tl.program_id(0)
    NT: tl.constexpr = N // BN
    KT: tl.constexpr = K // BK
    tiles = (tl.load(npp_ptr) // BM) * NT
    hd = tl.make_tensor_descriptor(h_ptr, shape=[m_max, K], strides=[K, 1], block_shape=[BM, BK])
    wd = tl.make_tensor_descriptor(w_ptr, shape=[num_w_rows, K], strides=[K, 1], block_shape=[BN, BK])
    yd = tl.make_tensor_descriptor(y_ptr, shape=[m_max, N], strides=[N, 1], block_shape=[BM, BN])
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    ki = -1
    tile = start - NUM_SMS
    pm = 0
    pn = 0
    e = 0
    for _ in tl.range(0, tl.cdiv(tiles - start, NUM_SMS) * KT, flatten=True):
        ki = tl.where(ki == KT - 1, 0, ki + 1)
        if ki == 0:
            tile += NUM_SMS
            pm = tile // NT
            pn = tile % NT
            e = tl.maximum(tl.load(blk_e_ptr + pm), 0)
        x = hd.load([pm * BM, ki * BK])
        y = wd.load([e * N + pn * BN, ki * BK])
        acc = tl.dot(x, y.T, acc)
        if ki == KT - 1:
            yd.store([pm * BM, pn * BN], acc.to(y_ptr.dtype.element_ty))
            acc = tl.zeros([BM, BN], dtype=tl.float32)


@triton.jit
def _ranked_up_swiglu_kernel(
    a_ptr,
    w_ptr,
    blk_e_ptr,
    npp_ptr,
    h_ptr,
    m_max,
    num_w_rows,
    alpha,
    limit,
    NUM_SMS: tl.constexpr,
    K: tl.constexpr,
    N2: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    TANH: tl.constexpr = False,
    x_scale_ptr=None,
    w_scale_ptr=None,
    F16: tl.constexpr = False,
    GAIN: tl.constexpr = 8.0,
):
    start = tl.program_id(0)
    NT: tl.constexpr = N2 // BN
    tiles = (tl.load(npp_ptr) // BM) * NT
    ad = tl.make_tensor_descriptor(a_ptr, shape=[m_max, K], strides=[K, 1], block_shape=[BM, BK])
    wd = tl.make_tensor_descriptor(w_ptr, shape=[num_w_rows, K], strides=[K, 1], block_shape=[BN, BK])
    hd = tl.make_tensor_descriptor(h_ptr, shape=[m_max, N2 // 2], strides=[N2 // 2, 1], block_shape=[BM, BN // 2])
    for tile in tl.range(start, tiles, NUM_SMS, flatten=True, warp_specialize=w_scale_ptr is None):
        pm = tile // NT
        pn = tile % NT
        e = tl.maximum(tl.load(blk_e_ptr + pm), 0)
        acc = tl.zeros([BM, BN], dtype=tl.float16 if F16 else tl.float32)
        for ki in range(K // BK):
            acc = tl.dot(ad.load([pm * BM, ki * BK]), wd.load([e * N2 + pn * BN, ki * BK]).T, acc, out_dtype=tl.float16 if F16 else tl.float32)
        if w_scale_ptr is not None:
            sx = tl.load(x_scale_ptr + pm * BM + tl.arange(0, BM))
            sw = tl.load(w_scale_ptr + e * N2 + pn * BN + tl.arange(0, BN))
            acc = acc.to(tl.float32) * sw[None, :] * sx[:, None]
        g, u = tl.split(tl.reshape(acc, (BM, BN // 2, 2)))
        g = tl.minimum(g, limit)
        u = tl.minimum(tl.maximum(u, -limit), limit)
        if TANH:
            half = 0.5 * g
            th = tl.inline_asm_elementwise(
                "tanh.approx.f32 $0, $1;",
                "=r,r",
                [alpha * half],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
            hv = (half * th + half) * (u + 1.0)
        else:
            hv = g * tl.sigmoid(alpha * g) * (u + 1.0)
        if w_scale_ptr is not None:
            hv = hv * GAIN
        hd.store([pm * BM, pn * (BN // 2)], hv.to(h_ptr.dtype.element_ty))


@triton.jit
def _ranked_down_kernel(
    h_ptr,
    w_ptr,
    blk_e_ptr,
    npp_ptr,
    y_ptr,
    m_max,
    num_w_rows,
    NUM_SMS: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    w_scale_ptr=None,
    F16: tl.constexpr = False,
    GAIN: tl.constexpr = 8.0,
):
    start = tl.program_id(0)
    NT: tl.constexpr = N // BN
    tiles = (tl.load(npp_ptr) // BM) * NT
    hd = tl.make_tensor_descriptor(h_ptr, shape=[m_max, K], strides=[K, 1], block_shape=[BM, BK])
    wd = tl.make_tensor_descriptor(w_ptr, shape=[num_w_rows, K], strides=[K, 1], block_shape=[BN, BK])
    yd = tl.make_tensor_descriptor(y_ptr, shape=[m_max, N], strides=[N, 1], block_shape=[BM, BN])
    for tile in tl.range(start, tiles, NUM_SMS, flatten=True, warp_specialize=w_scale_ptr is None):
        pm = tile // NT
        pn = tile % NT
        e = tl.maximum(tl.load(blk_e_ptr + pm), 0)
        acc = tl.zeros([BM, BN], dtype=tl.float16 if F16 else tl.float32)
        for ki in range(K // BK):
            x = hd.load([pm * BM, ki * BK])
            w = wd.load([e * N + pn * BN, ki * BK])
            if F16:
                acc = tl.dot(x, w.T, acc, out_dtype=tl.float16)
            elif w_scale_ptr is not None:
                acc = tl.dot(x, w.T, acc, max_num_imprecise_acc=BK)
            else:
                acc = tl.dot(x, w.T, acc)
        if w_scale_ptr is not None:
            sw = tl.load(w_scale_ptr + e * N + pn * BN + tl.arange(0, BN))
            acc = acc.to(tl.float32) * (sw / GAIN)[None, :]
        yd.store([pm * BM, pn * BN], acc.to(y_ptr.dtype.element_ty))


if _HAS_GLUON:

    @gluon.jit
    def _gl_up_load(
        a_desc,
        w_desc,
        blk_e_ptr,
        npp_ptr,
        a_smem,
        b_smem,
        a_ready,
        a_empty,
        b_ready,
        b_empty,
        NUM_SMS: gl.constexpr,
        N2: gl.constexpr,
        BM: gl.constexpr,
        BN: gl.constexpr,
        BK: gl.constexpr,
        KT: gl.constexpr,
        S: gl.constexpr,
    ):
        nblk = gl.load(npp_ptr) // BM
        NT: gl.constexpr = N2 // BN
        bi = 0
        it = 0
        for pm in range(gl.program_id(0), nblk, NUM_SMS):
            mbarrier.wait(a_empty, (bi & 1) ^ 1)
            mbarrier.expect(a_ready, KT * a_desc.block_type.nbytes)
            for ki in gl.static_range(KT):
                tma_load(a_desc, [pm * BM, ki * BK], a_ready, a_smem.index(ki))
            e = gl.maximum(gl.load(blk_e_ptr + pm), 0)
            for pn in range(NT):
                for ki in gl.static_range(KT):
                    s = it % S
                    mbarrier.wait(b_empty.index(s), ((it // S) & 1) ^ 1)
                    mbarrier.expect(b_ready.index(s), w_desc.block_type.nbytes)
                    tma_load(
                        w_desc,
                        [e * N2 + pn * BN, ki * BK],
                        b_ready.index(s),
                        b_smem.index(s),
                    )
                    it += 1
            bi += 1

    @gluon.jit
    def _gl_up_mma(
        h_desc,
        blk_e_ptr,
        x_scale_ptr,
        w_scale_ptr,
        npp_ptr,
        a_smem,
        b_smem,
        epi_smem,
        a_ready,
        a_empty,
        b_ready,
        b_empty,
        turn,
        alpha,
        limit,
        CID: gl.constexpr,
        NUM_SMS: gl.constexpr,
        N2: gl.constexpr,
        BM: gl.constexpr,
        BN: gl.constexpr,
        KT: gl.constexpr,
        S: gl.constexpr,
    ):
        nblk = gl.load(npp_ptr) // BM
        NT: gl.constexpr = N2 // BN
        FP8: gl.constexpr = x_scale_ptr is not None
        mma_layout: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BN, 32 if FP8 else 16])
        epi = epi_smem.index(CID)
        bi = 0
        tc = 0
        for pm in range(gl.program_id(0), nblk, NUM_SMS):
            if FP8:
                e = gl.load(blk_e_ptr + pm)
                xs = gl.load(x_scale_ptr + pm * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_layout)))
            mbarrier.wait(a_ready, bi & 1)
            for pn in range(CID, NT, 2):
                it = (bi * NT + pn) * KT
                if FP8:
                    ws = gl.load(w_scale_ptr + e * N2 + pn * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, mma_layout)))
                mbarrier.wait(turn.index(CID), tc & 1)
                acc = gl.zeros([BM, BN], gl.float32, mma_layout)
                for ki in gl.static_range(KT):
                    s = (it + ki) % S
                    mbarrier.wait(b_ready.index(s), ((it + ki) // S) & 1)
                    acc = warpgroup_mma(
                        a_smem.index(ki),
                        b_smem.index(s).permute((1, 0)),
                        acc,
                        is_async=True,
                    )
                    acc = warpgroup_mma_wait(1, deps=[acc])
                    if ki > 0:
                        mbarrier.arrive(b_empty.index((it + ki - 1) % S))
                mbarrier.arrive(turn.index(1 - CID))
                acc = warpgroup_mma_wait(0, deps=[acc])
                mbarrier.arrive(b_empty.index((it + KT - 1) % S))
                tc += 1
                if FP8:
                    acc = acc * ws[None, :] * xs[:, None]
                g, u = gl.split(gl.reshape(acc, [BM, BN // 2, 2]))
                g = gl.minimum(g, limit)
                u = gl.minimum(gl.maximum(u, -limit), limit)
                half = 0.5 * g
                th = gl.inline_asm_elementwise(
                    "tanh.approx.f32 $0, $1;",
                    "=r,r",
                    [alpha * half],
                    dtype=gl.float32,
                    is_pure=True,
                    pack=1,
                )
                hv = (half * th + half) * (u + 1.0)
                if FP8:
                    hv = (hv * 8.0).to(gl.float8e4nv)
                else:
                    hv = hv.to(gl.bfloat16)
                tma.store_wait(0)
                epi.store(hv)
                fence_async_shared()
                tma_store(h_desc, [pm * BM, pn * (BN // 2)], epi)
            mbarrier.arrive(a_empty)
            bi += 1
        tma.store_wait(0)

    @gluon.jit
    def _gl_up_swiglu_kernel(
        a_desc,
        w_desc,
        h_desc,
        blk_e_ptr,
        x_scale_ptr,
        w_scale_ptr,
        npp_ptr,
        alpha,
        limit,
        NUM_SMS: gl.constexpr,
        N2: gl.constexpr,
        BM: gl.constexpr,
        BN: gl.constexpr,
        BK: gl.constexpr,
        KT: gl.constexpr,
        S: gl.constexpr,
    ):
        dtype: gl.constexpr = gl.float8e4nv if x_scale_ptr is not None else gl.bfloat16
        a_smem = gl.allocate_shared_memory(dtype, [KT, BM, BK], a_desc.layout)
        b_smem = gl.allocate_shared_memory(dtype, [S, BN, BK], w_desc.layout)
        epi_smem = gl.allocate_shared_memory(dtype, [2, BM, BN // 2], h_desc.layout)
        a_ready = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        a_empty = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        b_ready = gl.allocate_shared_memory(gl.int64, [S, 1], mbarrier.MBarrierLayout())
        b_empty = gl.allocate_shared_memory(gl.int64, [S, 1], mbarrier.MBarrierLayout())
        turn = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
        mbarrier.init(a_ready, count=1)
        mbarrier.init(a_empty, count=2)
        for i in gl.static_range(2):
            mbarrier.init(turn.index(i), count=1)
        for i in gl.static_range(S):
            mbarrier.init(b_ready.index(i), count=1)
            mbarrier.init(b_empty.index(i), count=1)
        mbarrier.arrive(turn.index(0))
        gl.warp_specialize(
            [
                (_gl_up_mma, (h_desc, blk_e_ptr, x_scale_ptr, w_scale_ptr, npp_ptr, a_smem, b_smem, epi_smem, a_ready, a_empty, b_ready, b_empty, turn, alpha, limit, 0, NUM_SMS, N2, BM, BN, KT, S)),
                (_gl_up_mma, (h_desc, blk_e_ptr, x_scale_ptr, w_scale_ptr, npp_ptr, a_smem, b_smem, epi_smem, a_ready, a_empty, b_ready, b_empty, turn, alpha, limit, 1, NUM_SMS, N2, BM, BN, KT, S)),
                (_gl_up_load, (a_desc, w_desc, blk_e_ptr, npp_ptr, a_smem, b_smem, a_ready, a_empty, b_ready, b_empty, NUM_SMS, N2, BM, BN, BK, KT, S)),
            ],
            [4, 1],
            [232, 40],
        )


_GL_BN, _GL_BK, _GL_STAGES = 128, 64, 8


def _gluon_up_ok(a: torch.Tensor, w13: torch.Tensor, bm: int) -> bool:
    k, n2 = a.shape[1], w13.shape[1]
    return _HAS_GLUON and bm == 128 and _is_real_cuda(a) and torch.cuda.get_device_capability(a.device)[0] == 9 and k % _GL_BK == 0 and k <= 512 and n2 % (2 * _GL_BN) == 0


def _gluon_up(a, w13, blk_e, npp, h, alpha, limit, bm, num_sms, x_scale=None, w_scale=None):
    k, n2 = a.shape[1], w13.shape[1]
    fp8 = x_scale is not None
    bk = 128 if fp8 else _GL_BK
    stages = 8 if fp8 else (4 if k > 256 else _GL_STAGES)
    dtype = gl.float8e4nv if fp8 else gl.bfloat16
    lay = gl.NVMMASharedLayout.get_default_for
    ad = TensorDescriptor.from_tensor(a, [bm, bk], lay([bm, bk], dtype))
    wd = TensorDescriptor.from_tensor(w13.view(-1, k), [_GL_BN, bk], lay([_GL_BN, bk], dtype))
    hd = TensorDescriptor.from_tensor(h, [bm, _GL_BN // 2], lay([bm, _GL_BN // 2], dtype))
    _gl_up_swiglu_kernel[(num_sms,)](
        ad,
        wd,
        hd,
        blk_e,
        x_scale,
        w_scale,
        npp,
        alpha,
        limit,
        NUM_SMS=num_sms,
        N2=n2,
        BM=bm,
        BN=_GL_BN,
        BK=bk,
        KT=k // bk,
        S=stages,
        num_warps=4,
    )


def magi2_moe_ranked_supported(device: torch.device, head_dim: int, intermediate_size: int) -> bool:
    if device.type != "cuda" or torch.version.cuda is None or head_dim % 64 or head_dim > 512 or (2 * intermediate_size) % 256:
        return False
    major = torch.cuda.get_device_capability(device)[0]
    return (major == 9 and _HAS_GLUON) or major in (10, 12)


def magi2_moe_bf16_ranked(
    tokens: torch.Tensor,
    topk_ids: torch.Tensor,
    ranks: torch.Tensor,
    counts: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    alpha: float = SWIGLU7_ALPHA,
    limit: float = SWIGLU7_LIMIT,
    bm: int = 128,
    dn_bn: int = 256,
    dn_bk: int = 64,
    dn_cfg: tuple[int, int] = (8, 3),
    w13_scale: torch.Tensor | None = None,
    w2_scale: torch.Tensor | None = None,
    activation_qmax: float | None = None,
) -> torch.Tensor:
    """Process ranked BF16 tokens with BF16, per-channel FP8 or block-scaled NVFP4 experts."""
    dev = tokens.device
    num_sms = _ensure_triton_allocator(dev)
    nvfp4 = w13.dtype == torch.uint8
    n, d = tokens.shape
    top_k = topk_ids.shape[1]
    num_experts = counts.numel()
    if torch.cuda.get_device_capability(dev)[0] == 12:
        # SM120 uses warp-level MMA. Keep multiple CTAs active per SM while
        # limiting padding for short sequences and small expert batches.
        rows = triton.cdiv(n * top_k, num_experts)
        wide = nvfp4 or (w13_scale is not None and activation_qmax is not None)
        tile = 128 if wide else (64 if w13_scale is not None else 32)
        bm = min(tile, max(32, triton.next_power_of_2(rows)))
        num_sms *= 2 if wide else 3
    m_max = triton.cdiv(n * top_k + num_experts * (bm - 1), bm) * bm
    off = _get_staging_buffer(("moe_off", dev.index), (num_experts,), torch.int32, dev)
    npp = _get_staging_buffer(("moe_npp", dev.index), (1,), torch.int32, dev)
    _align_scan_kernel[(1,)](counts, off, npp, num_experts, BM=bm, BLOCK=triton.next_power_of_2(num_experts), num_warps=8)
    # Reuse the scatter buffer for the BF16 down-projection output.
    y = torch.empty((m_max, d), dtype=torch.bfloat16, device=dev)
    if nvfp4:
        from lightx2v.common.ops.mm.nvfp4_grouped import pack_nvfp4, ranked_experts

        # Pack each input once, before routing replicates it across top-k experts.
        x, tok_scale = tokens.contiguous(), None
        storage = y.view(torch.uint8).flatten()
        packed_bytes = m_max * (d // 2)
        a = storage[:packed_bytes].view(m_max, d // 2)
        a_scale = storage[packed_bytes : packed_bytes + m_max * (d // 16)].view(torch.float8_e4m3fn)
    elif w13_scale is not None:
        if activation_qmax is not None:
            x, tok_scale = w8a8.fp8_quantize(tokens, qmax=activation_qmax, eps=1e-8)
        else:
            x, tok_scale = w8a8.fp8_quantize(tokens)
        a = y.view(torch.float8_e4m3fn).view(-1, d)[:m_max]
        a_scale = _get_staging_buffer(("moe_a_scale", dev.index), (m_max,), torch.float32, dev)
    else:
        x, a = tokens.contiguous(), y
        tok_scale = a_scale = None
    pos = _get_staging_buffer(("moe_pos", dev.index), (n * top_k,), torch.int32, dev)
    blk_e = _get_staging_buffer(("moe_blke", dev.index), (m_max // bm,), torch.int32, dev)
    r_rows = 8 if nvfp4 else 16
    _scatter_ranked_kernel[(triton.cdiv(n, r_rows),)](
        x,
        topk_ids,
        ranks,
        off,
        a,
        pos,
        blk_e,
        n,
        D=d,
        TOP_K=top_k,
        BM=bm,
        R=r_rows,
        tok_scale_ptr=tok_scale,
        a_scale_ptr=a_scale,
        NVFP4_PACK=pack_nvfp4 if nvfp4 else None,
        num_warps=4,
    )

    if nvfp4:
        ranked_experts(a, a_scale, w13, w13_scale, w2, w2_scale, blk_e, npp, y, alpha, limit, bm, num_sms)
    else:
        _ranked_projections(a, a_scale, w13, w13_scale, w2, w2_scale, blk_e, npp, y, alpha, limit, bm, num_sms, dn_bn, dn_bk, dn_cfg, activation_qmax)

    out = torch.empty((n, d), dtype=tokens.dtype, device=dev)
    _combine_kernel[(n,)](y, pos, topk_weights.float().contiguous(), out, D=d, TOP_K=top_k)
    return out


def _ranked_projections(a, a_scale, w13, w13_scale, w2, w2_scale, blk_e, npp, y, alpha, limit, bm, num_sms, dn_bn, dn_bk, dn_cfg, activation_qmax):
    m_max, d = a.shape
    dev = a.device
    major = torch.cuda.get_device_capability(dev)[0]
    sm120 = major == 12
    n2, inter = w13.shape[1], w13.shape[1] // 2
    h = a.new_empty((m_max, inter))
    # Preserve MAGI's ranked layout and per-channel scales in the fused projections.
    # SwiGLU7 bounds |gate * sigmoid(alpha * gate) * (up + 1)| by 7 * 8.
    # Map the bound to the requested activation range, avoiding a BF16 spill.
    f16 = activation_qmax is not None
    gain = (activation_qmax or torch.finfo(torch.float8_e4m3fn).max) / (limit * (limit + 1))
    fp8 = w13_scale is not None
    if sm120:
        dn_bn, dn_bk, dn_cfg = (128 if d % 128 == 0 else 64), 128 if f16 else 64, (4, 3)
    elif fp8:
        dn_bn, dn_bk, dn_cfg = 128, 128, (8, 4)
    if major == 9 and not f16 and _gluon_up_ok(a, w13, bm):
        _gluon_up(a, w13.contiguous(), blk_e, npp, h, alpha, limit, bm, num_sms, a_scale, w13_scale)
    elif major in (10, 12) or f16:
        _ranked_up_swiglu_kernel[(num_sms,)](
            a,
            w13,
            blk_e,
            npp,
            h,
            m_max,
            w13.shape[0] * n2,
            alpha,
            limit,
            NUM_SMS=num_sms,
            K=d,
            N2=n2,
            BM=bm,
            BN=128 if sm120 else 256,
            BK=128 if fp8 and not sm120 else min(64, d),
            TANH=True,
            F16=f16,
            GAIN=gain,
            x_scale_ptr=a_scale,
            w_scale_ptr=w13_scale,
            num_warps=8 if fp8 and not sm120 else 4,
            num_stages=3 if sm120 else 4,
        )
    else:
        raise ValueError("MAGI-2 ranked MoE requires sm90 with Gluon, sm100 or sm120")

    down_kernel = _ranked_down_kernel if fp8 or major in (10, 12) else _down_bf16_kernel
    if major == 10 and not fp8:
        dn_cfg = (4, 3)
    down_kernel[(num_sms,)](
        h,
        w2,
        blk_e,
        npp,
        y,
        m_max,
        w2.shape[0] * d,
        NUM_SMS=num_sms,
        K=inter,
        N=d,
        BM=bm,
        BN=min(dn_bn, d),
        BK=dn_bk,
        num_warps=dn_cfg[0],
        num_stages=dn_cfg[1],
        **({"w_scale_ptr": w2_scale, "F16": f16, "GAIN": gain} if fp8 else {}),
    )


@triton.jit
def _weighted_combine_kernel(
    y_ptr,
    order_inv_ptr,
    weights_ptr,
    out_ptr,
    D: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Gather-sum TOP_K routed expert outputs per (head, token) in FP32 without scatter atomics."""
    th = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = col < D
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    base_route = th * TOP_K
    for k in tl.static_range(TOP_K):
        row = tl.load(order_inv_ptr + base_route + k).to(tl.int64)
        w = tl.load(weights_ptr + base_route + k).to(tl.float32)
        val = tl.load(y_ptr + row * D + col, mask=mask, other=0.0).to(tl.float32)
        acc += w * val
    tl.store(out_ptr + th * D + col, acc.to(out_ptr.dtype.element_ty), mask=mask)


def _mh_moe_mate_bf16(
    tokens: torch.Tensor,
    gate: torch.Tensor,
    expert_bias: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    score_func: str,
    num_heads: int,
    num_experts: int,
) -> torch.Tensor:
    """Lossless BF16 multi-head MoE via MATE grouped GEMM + Triton SwiGLU7 + FP32 weighted combine."""
    num_tokens, _, head_dim = tokens.shape
    if num_tokens == 0:
        return torch.empty_like(tokens)
    inter = w13.shape[1] // 2
    max_h_bytes = int(float(os.environ.get("MAGI2_MOE_MAX_H_GB", "1.6")) * (1024**3))
    # Peak scratch holds gu [rows, 2*inter] + act [rows, inter] in BF16 = 6 * inter bytes per routed row.
    bytes_per_tok = max(1, num_heads * top_k * inter * 6)
    chunk_tokens = max(1024, max_h_bytes // bytes_per_tok)
    if num_tokens > chunk_tokens:
        out = torch.empty_like(tokens)
        for start in range(0, num_tokens, chunk_tokens):
            end = min(start + chunk_tokens, num_tokens)
            out[start:end] = _mh_moe_mate_bf16(
                tokens[start:end],
                gate,
                expert_bias,
                w13,
                w2,
                top_k,
                route_scale,
                route_norm,
                score_func,
                num_heads,
                num_experts,
            )
        return out

    dev = tokens.device
    total_experts = num_heads * num_experts

    # Exact FP32 routing matching _mh_moe_torch_fallback.
    per_head = tokens.float().transpose(0, 1)  # [H, N, D]
    gate_t = gate.view(num_heads, num_experts, head_dim).transpose(1, 2).float()
    logits = torch.bmm(per_head, gate_t)  # [H, N, E]
    scores = F.softmax(logits, dim=-1) if score_func == "softmax" else logits.sigmoid()
    biased = scores + expert_bias.view(num_heads, 1, num_experts)
    topk_ids = torch.topk(biased.reshape(-1, num_experts), k=top_k, dim=-1, sorted=False)[1].view(num_heads, num_tokens, top_k)  # [H, N, K]
    topk_weights = scores.gather(-1, topk_ids)
    if route_norm and top_k > 1:
        topk_weights = F.normalize(topk_weights, p=1, dim=-1, eps=ROUTE_NORM_EPS)
    topk_weights = (topk_weights * route_scale).contiguous()

    # Flatten across local heads into [0 .. H*E - 1] with zero host synchronization.
    # Narrowing expert IDs to int16 (when total_experts <= 32767) accelerates GPU radix argsort ~3x.
    id_dtype = torch.int16 if total_experts <= 32767 else torch.int32
    head_offsets = (torch.arange(num_heads, device=dev, dtype=id_dtype) * num_experts).view(num_heads, 1, 1)
    global_ids = (topk_ids.to(id_dtype) + head_offsets).reshape(-1)
    order = torch.argsort(global_ids)
    sorted_ids = global_ids.index_select(0, order).to(torch.int32)
    counts = torch.bincount(sorted_ids, minlength=total_experts).to(torch.int32)

    per_head_bf16 = tokens.transpose(0, 1).contiguous().view(num_heads * num_tokens, head_dim).bfloat16()
    tok_idx = torch.div(order, top_k, rounding_mode="floor")
    a = per_head_bf16.index_select(0, tok_idx).contiguous()
    del per_head_bf16, tok_idx, sorted_ids, global_ids

    total_rows = a.shape[0]
    w13_c = w13 if w13.is_contiguous() else w13.contiguous()
    w2_c = w2 if w2.is_contiguous() else w2.contiguous()
    gu = torch.empty((total_rows, w13_c.shape[1]), dtype=torch.bfloat16, device=dev)
    _mate_ragged_moe_gemm_16bit(a, w13_c, counts, gu, gemm_mode="per_expert", major_a_mode="K", major_b_mode="K")
    del a
    act = swiglu7_interleaved(gu)
    del gu
    y = torch.empty((total_rows, head_dim), dtype=torch.bfloat16, device=dev)
    _mate_ragged_moe_gemm_16bit(act, w2_c, counts, y, gemm_mode="per_expert", major_a_mode="K", major_b_mode="K")
    del act

    order_inv = torch.empty((total_rows,), dtype=torch.int32, device=dev)
    order_inv.scatter_(0, order, torch.arange(total_rows, device=dev, dtype=torch.int32))
    out_hn = torch.empty((num_heads * num_tokens, head_dim), dtype=tokens.dtype, device=dev)
    block_d = min(512, triton.next_power_of_2(head_dim))
    _weighted_combine_kernel[(num_heads * num_tokens, triton.cdiv(head_dim, block_d))](
        y,
        order_inv,
        topk_weights.reshape(-1),
        out_hn,
        D=head_dim,
        TOP_K=top_k,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out_hn.view(num_heads, num_tokens, head_dim).transpose(0, 1).contiguous()


def _mh_moe_mate_fp8(
    tokens: torch.Tensor,
    gate: torch.Tensor,
    expert_bias: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    score_func: str,
    num_heads: int,
    num_experts: int,
) -> torch.Tensor:
    """Blockwise W8A8 (1x128 / 128x128) multi-head MoE via MATE ragged_m_moe_gemm_8bit + fused SwiGLU7+quant."""
    num_tokens, _, head_dim = tokens.shape
    if num_tokens == 0:
        return torch.empty_like(tokens)
    inter = w13.shape[1] // 2
    max_h_bytes = int(float(os.environ.get("MAGI2_MOE_MAX_H_GB", "1.6")) * (1024**3))
    # Peak scratch holds gu [rows, 2*inter] in BF16 (4*inter B) + hq [rows, inter] in FP8 (1*inter B) = 5*inter B/row.
    bytes_per_tok = max(1, num_heads * top_k * inter * 5)
    chunk_tokens = max(1024, max_h_bytes // bytes_per_tok)
    if num_tokens > chunk_tokens:
        out = torch.empty_like(tokens)
        for start in range(0, num_tokens, chunk_tokens):
            end = min(start + chunk_tokens, num_tokens)
            out[start:end] = _mh_moe_mate_fp8(
                tokens[start:end],
                gate,
                expert_bias,
                w13,
                w2,
                w13_scale,
                w2_scale,
                top_k,
                route_scale,
                route_norm,
                score_func,
                num_heads,
                num_experts,
            )
        return out

    dev = tokens.device
    total_experts = num_heads * num_experts

    # Exact FP32 routing matching BF16 reference.
    per_head = tokens.float().transpose(0, 1)  # [H, N, D]
    gate_t = gate.view(num_heads, num_experts, head_dim).transpose(1, 2).float()
    logits = torch.bmm(per_head, gate_t)  # [H, N, E]
    scores = F.softmax(logits, dim=-1) if score_func == "softmax" else logits.sigmoid()
    biased = scores + expert_bias.view(num_heads, 1, num_experts)
    topk_ids = torch.topk(biased, k=top_k, dim=-1, sorted=False)[1]  # [H, N, K]
    topk_weights = scores.gather(-1, topk_ids)
    if route_norm and top_k > 1:
        topk_weights = F.normalize(topk_weights, p=1, dim=-1, eps=ROUTE_NORM_EPS)
    topk_weights = (topk_weights * route_scale).contiguous()

    id_dtype = torch.int16 if total_experts <= 32767 else torch.int32
    head_offsets = (torch.arange(num_heads, device=dev, dtype=id_dtype) * num_experts).view(num_heads, 1, 1)
    global_ids = (topk_ids.to(id_dtype) + head_offsets).reshape(-1)
    order = torch.argsort(global_ids)
    sorted_ids = global_ids.index_select(0, order).to(torch.int32)
    counts = torch.bincount(sorted_ids, minlength=total_experts).to(torch.int32)

    per_head_bf16 = tokens.transpose(0, 1).contiguous().view(num_heads * num_tokens, head_dim).bfloat16()
    tok_idx = torch.div(order, top_k, rounding_mode="floor")
    a = per_head_bf16.index_select(0, tok_idx).contiguous()
    del per_head_bf16, tok_idx, sorted_ids, global_ids

    total_rows = a.shape[0]
    aq, a_s = quant_act_fp8_1x128(a)
    del a
    w13_c = w13 if w13.is_contiguous() else w13.contiguous()
    w13_sc = w13_scale if w13_scale.is_contiguous() else w13_scale.contiguous()
    w2_c = w2 if w2.is_contiguous() else w2.contiguous()
    w2_sc = w2_scale if w2_scale.is_contiguous() else w2_scale.contiguous()

    gu = torch.empty((total_rows, w13_c.shape[1]), dtype=torch.bfloat16, device=dev)
    _mate_ragged_moe_gemm_8bit(
        (aq, a_s),
        (w13_c, w13_sc),
        counts,
        out=gu,
        gemm_mode="per_expert",
        major_a_mode="K",
        major_b_mode="K",
        scale_granularity_mnk=(1, 128, 128),
    )
    del aq, a_s
    hq, h_s = swiglu7_fp8_1x128(gu)
    del gu
    y = torch.empty((total_rows, head_dim), dtype=torch.bfloat16, device=dev)
    _mate_ragged_moe_gemm_8bit(
        (hq, h_s),
        (w2_c, w2_sc),
        counts,
        out=y,
        gemm_mode="per_expert",
        major_a_mode="K",
        major_b_mode="K",
        scale_granularity_mnk=(1, 128, 128),
    )
    del hq, h_s

    order_inv = torch.empty((total_rows,), dtype=torch.int32, device=dev)
    order_inv.scatter_(0, order, torch.arange(total_rows, device=dev, dtype=torch.int32))
    out_hn = torch.empty((num_heads * num_tokens, head_dim), dtype=tokens.dtype, device=dev)
    block_d = min(512, triton.next_power_of_2(head_dim))
    _weighted_combine_kernel[(num_heads * num_tokens, triton.cdiv(head_dim, block_d))](
        y,
        order_inv,
        topk_weights.reshape(-1),
        out_hn,
        D=head_dim,
        TOP_K=top_k,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out_hn.view(num_heads, num_tokens, head_dim).transpose(0, 1).contiguous()


def _mh_moe_torch_fallback(
    tokens: torch.Tensor,
    gate: torch.Tensor,
    expert_bias: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    score_func: str,
    num_heads: int,
    num_experts: int,
) -> torch.Tensor:
    # Routing is per token, so token-chunking is exact; the unchunked body allocates several
    # full-sequence fp32 intermediates (gathered rows, y_sorted/y_orig and its .float()), which
    # peaks at multiple GiB per call on long clips and OOMs 80 GiB cards next to resident weights.
    chunk_tokens = int(os.environ.get("MAGI2_MOE_FALLBACK_CHUNK_TOKENS", "32768"))
    if tokens.shape[0] > chunk_tokens:
        return torch.cat(
            [
                _mh_moe_torch_fallback(
                    tokens[start : start + chunk_tokens],
                    gate,
                    expert_bias,
                    w13,
                    w2,
                    top_k,
                    route_scale,
                    route_norm,
                    score_func,
                    num_heads,
                    num_experts,
                )
                for start in range(0, tokens.shape[0], chunk_tokens)
            ]
        )
    num_tokens, _, head_dim = tokens.shape
    per_head = tokens.float().transpose(0, 1)
    gate_t = gate.view(num_heads, num_experts, head_dim).transpose(1, 2).float()
    logits = torch.bmm(per_head, gate_t)
    scores = F.softmax(logits, dim=-1) if score_func == "softmax" else logits.sigmoid()
    biased = scores + expert_bias.view(num_heads, 1, num_experts)
    topk_ids = torch.topk(biased, k=top_k, dim=-1, sorted=False)[1]
    topk_weights = scores.gather(-1, topk_ids)
    if route_norm and top_k > 1:
        topk_weights = F.normalize(topk_weights, p=1, dim=-1, eps=ROUTE_NORM_EPS)
    topk_weights = topk_weights * route_scale

    out = torch.zeros((num_heads, num_tokens, head_dim), dtype=torch.float32, device=tokens.device)
    for h in range(num_heads):
        h_tok = tokens[:, h, :]
        h_ids = topk_ids[h]
        h_w = topk_weights[h]
        w13_h = w13[h * num_experts : (h + 1) * num_experts]
        w2_h = w2[h * num_experts : (h + 1) * num_experts]
        flat_ids = h_ids.reshape(-1)
        order = torch.argsort(flat_ids, stable=True)
        sorted_ids = flat_ids[order]
        counts = torch.bincount(sorted_ids, minlength=num_experts).tolist()
        tok_idx = order // top_k
        gathered = h_tok.index_select(0, tok_idx).bfloat16()
        splits = torch.split(gathered, counts, dim=0)
        res_chunks = []
        for e_idx, chunk in enumerate(splits):
            if chunk.shape[0] == 0:
                res_chunks.append(chunk)
                continue
            gu = F.linear(chunk, w13_h[e_idx].bfloat16()).float()
            g, u = gu[..., ::2], gu[..., 1::2]
            g = g.clamp(max=SWIGLU7_LIMIT)
            u = u.clamp(min=-SWIGLU7_LIMIT, max=SWIGLU7_LIMIT)
            act = (g * torch.sigmoid(SWIGLU7_ALPHA * g) * (u + 1.0)).bfloat16()
            res_chunks.append(F.linear(act, w2_h[e_idx].bfloat16()))
        y_sorted = torch.cat(res_chunks, dim=0)
        y_orig = torch.empty_like(y_sorted)
        y_orig[order] = y_sorted
        y_orig = y_orig.view(num_tokens, top_k, head_dim).float() * h_w.unsqueeze(-1)
        out[h] = y_orig.sum(dim=1)
    return out.transpose(0, 1).to(tokens.dtype)



def _mh_moe_biren_bmm(
    tokens: torch.Tensor,
    gate: torch.Tensor,
    expert_bias: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    score_func: str,
    num_heads: int,
    num_experts: int,
    w13_scale: torch.Tensor | None = None,
    w2_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Biren BR166M fast MHMoE path:
    - Per-head 2D F.linear routing (avoids BR166M 3D transpose(0,1).contiguous() NaN bug on dim0=2)
    - torch_br.supa_moe_bincount (64x faster than torch.bincount on SUPA)
    - Experts sorted by token count and grouped into batched torch.bmm (grp=16, contiguous weights)
    - Single vectorized index_select pack + single fused index_select unpack (zero Python slice-copy loops)
    - torch.stack(out_heads, dim=1) (avoids BR166M Split_0 in-place slice-write bug on dim0=2)
    """
    import torch_br

    n_tok, _, head_dim = tokens.shape
    if n_tok == 0:
        return torch.empty_like(tokens)
    device = tokens.device
    grp = int(os.environ.get("MAGI2_BIREN_MOE_GRP", "32"))
    gate_3d = gate.view(num_heads, num_experts, head_dim).float()
    eb_2d = expert_bias.view(num_heads, num_experts)

    out_heads = []
    for h in range(num_heads):
        tok_h = tokens[:, h, :].contiguous()
        logits_h = F.linear(tok_h.float(), gate_3d[h].contiguous())
        scores_h = F.softmax(logits_h, dim=-1) if score_func == "softmax" else logits_h.sigmoid()
        bias_scores_h = scores_h + eb_2d[h].unsqueeze(0)
        _, topk_idx_h = torch.topk(bias_scores_h, k=top_k, dim=-1)
        topk_w_h = scores_h.gather(-1, topk_idx_h)
        if route_norm and top_k > 1:
            topk_w_h = F.normalize(topk_w_h, p=1, dim=-1, eps=ROUTE_NORM_EPS)
        topk_w_h = topk_w_h * route_scale

        idx_h = topk_idx_h.contiguous().reshape(-1)
        sorted_e, order = torch.sort(idx_h)
        counts_cpu = torch_br.supa_moe_bincount(sorted_e.int(), None, num_experts, False).cpu().tolist()
        src_tok_cpu = (order // top_k).cpu()
        order_cpu = order.cpu()
        tok_h_pad = torch.cat([tok_h.bfloat16(), tok_h.new_zeros((1, head_dim), dtype=torch.bfloat16)], dim=0)

        offsets = [0]
        for c in counts_cpu:
            offsets.append(offsets[-1] + c)

        active = sorted([e for e in range(num_experts) if counts_cpu[e] > 0], key=lambda e: counts_cpu[e])
        base_e = h * num_experts

        # Bulk-dequantize this head's INT8 experts once (w13 ~1.0 GiB, w2 ~0.5 GiB transient BF16).
        # Eliminates per-expert Python cast+stack kernel overhead (~34x faster on BR166M).
        use_w13_int8 = w13.dtype == torch.int8 and w13_scale is not None
        use_w2_int8 = w2.dtype == torch.int8 and w2_scale is not None
        w13_head_bf = (
            w13[base_e : base_e + num_experts].to(torch.bfloat16) * w13_scale[base_e : base_e + num_experts]
            if use_w13_int8
            else None
        )
        w2_head_bf = (
            w2[base_e : base_e + num_experts].to(torch.bfloat16) * w2_scale[base_e : base_e + num_experts]
            if use_w2_int8
            else None
        )

        # Bounded-memory dynamic grouping: batch all experts up to c <= 4096 into large bmm calls
        # (~16x fewer kernel launches than B=1 looping on 540p/720p token counts).
        y_flat = torch.empty((n_tok * top_k, head_dim), dtype=torch.bfloat16, device=device)
        max_grp_tokens = int(os.environ.get("MAGI2_BIREN_MOE_MAX_GRP_TOKENS", "24576"))
        max_single_chunk = int(os.environ.get("MAGI2_BIREN_MOE_MAX_SINGLE_CHUNK", "4096"))

        def _run_expert_batch(es_b, cs_b, g_idx_cpu_b, dst_order_cpu_b, valid_local_cpu_b):
            B = len(es_b)
            M = g_idx_cpu_b.shape[1]
            # Pad M to even on BR166M dual-die when B == 1 or odd M if needed
            g_idx = g_idx_cpu_b.reshape(-1).to(device, non_blocking=True)
            bx = tok_h_pad.index_select(0, g_idx).view(B, M, head_dim)
            if use_w13_int8:
                if B == 1:
                    bw13 = w13_head_bf[es_b[0] : es_b[0] + 1]
                else:
                    local_e_idx = torch.tensor(es_b, device=device, dtype=torch.long)
                    bw13 = w13_head_bf.index_select(0, local_e_idx)
                h1 = torch.bmm(bx, bw13)
            else:
                e_idx = torch.tensor([base_e + e for e in es_b], device=device, dtype=torch.long)
                bw13 = w13.index_select(0, e_idx).bfloat16().transpose(1, 2).contiguous()
                h1 = torch.bmm(bx, bw13)
            del bx, bw13
            act = swiglu7_interleaved(h1)
            del h1
            if use_w2_int8:
                bw2 = w2_head_bf[es_b[0] : es_b[0] + 1] if B == 1 else w2_head_bf.index_select(0, local_e_idx)
                bo = torch.bmm(act, bw2)
            else:
                bw2 = w2.index_select(0, e_idx).bfloat16().transpose(1, 2).contiguous()
                bo = torch.bmm(act, bw2)
            del act, bw2
            bo_2d = bo.reshape(B * M, head_dim)
            if valid_local_cpu_b is not None:
                v_idx = valid_local_cpu_b.to(device, non_blocking=True)
                bo_valid = bo_2d.index_select(0, v_idx)
            else:
                bo_valid = bo_2d
            dst_idx = dst_order_cpu_b.to(device, non_blocking=True)
            y_flat.index_copy_(0, dst_idx, bo_valid.to(torch.bfloat16))
            del bo, bo_2d, bo_valid

        small_active = [e for e in active if counts_cpu[e] <= 4096]
        large_active = [e for e in active if counts_cpu[e] > 4096]

        # 1. Batch small/medium experts with bounded B * M <= max_grp_tokens and even M.
        i = 0
        while i < len(small_active):
            es = []
            while i < len(small_active) and len(es) < grp:
                cand_e = small_active[i]
                cand_m = counts_cpu[cand_e]
                if cand_m % 2 == 1:
                    cand_m += 1
                if es and (len(es) + 1) * cand_m > max_grp_tokens:
                    break
                es.append(cand_e)
                i += 1
            B = len(es)
            cs = [counts_cpu[e] for e in es]
            M = max(cs)
            if M % 2 == 1:
                M += 1
            g_idx_cpu = torch.full((B, M), n_tok, dtype=torch.long)
            dst_parts = []
            val_parts = []
            for j, (e, c) in enumerate(zip(es, cs)):
                o = offsets[e]
                g_idx_cpu[j, :c] = src_tok_cpu[o : o + c]
                dst_parts.append(order_cpu[o : o + c])
                val_parts.append(torch.arange(j * M, j * M + c, dtype=torch.long))
            _run_expert_batch(es, cs, g_idx_cpu, torch.cat(dst_parts), torch.cat(val_parts))

        # 2. Run hot/large experts individually in bounded chunks (zero cross-expert padding!).
        for e in large_active:
            c = counts_cpu[e]
            o = offsets[e]
            for s0 in range(0, c, max_single_chunk):
                s1 = min(c, s0 + max_single_chunk)
                clen = s1 - s0
                M = clen + (clen % 2)
                g_idx_cpu = torch.full((1, M), n_tok, dtype=torch.long)
                g_idx_cpu[0, :clen] = src_tok_cpu[o + s0 : o + s1]
                val_idx = None if M == clen else torch.arange(clen, dtype=torch.long)
                _run_expert_batch([e], [clen], g_idx_cpu, order_cpu[o + s0 : o + s1], val_idx)

        del w13_head_bf, w2_head_bf
        y_orig = y_flat.view(n_tok, top_k, head_dim) * topk_w_h.to(torch.bfloat16).unsqueeze(-1)
        out_heads.append(y_orig.sum(dim=1).to(tokens.dtype))

    return torch.stack(out_heads, dim=1)


@torch.library.custom_op("lightx2v::magi2_mh_moe_ranked", mutates_args=())
def magi2_mh_moe_ranked_op(
    tokens: torch.Tensor,
    gate3: torch.Tensor,
    gate_fp32: torch.Tensor,
    expert_bias: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    score_func: str,
    num_heads: int,
    num_experts: int,
    w13_scale: torch.Tensor | None = None,
    w2_scale: torch.Tensor | None = None,
    activation_qmax: float | None = None,
) -> torch.Tensor:
    if tokens.device.type == "supa" and w13.dtype == torch.int8 and w2.dtype == torch.int8 and w13_scale is not None and w2_scale is not None:
        _log_attn_path_once("MoE path: Biren BR166M W8A16 INT8 grouped matmul (_mh_moe_biren_bmm)")
        return _mh_moe_biren_bmm(
            tokens, gate_fp32, expert_bias, w13, w2, top_k, route_scale, route_norm, score_func, num_heads, num_experts,
            w13_scale=w13_scale, w2_scale=w2_scale,
        )
    head_dim = tokens.shape[2]
    inter = w13.shape[1] // 2
    nvfp4 = w13.dtype == torch.uint8
    fp8 = w13.dtype == torch.float8_e4m3fn
    fp8_blockwise = fp8 and _is_fp8_blockwise(w13, w13_scale) and _is_fp8_blockwise(w2, w2_scale)
    if fp8_blockwise:
        if not _HAS_MATE_MOE_GEMM_8BIT:
            raise RuntimeError("MAGI-2 blockwise FP8 experts require mate.gemm.ragged_m_moe_gemm_8bit")
        _log_attn_path_once("MoE path: MATE ragged_m_moe_gemm_8bit (MUSA blockwise FP8)")
        return _mh_moe_mate_fp8(
            tokens,
            gate_fp32,
            expert_bias,
            w13,
            w2,
            w13_scale,
            w2_scale,
            top_k,
            route_scale,
            route_norm,
            score_func,
            num_heads,
            num_experts,
        )
    if nvfp4:
        if torch.cuda.get_device_capability(tokens.device)[0] != 12:
            raise ValueError("MAGI-2 NVFP4 ranked experts require SM120")
        for w, scales, k in ((w13, w13_scale, head_dim), (w2, w2_scale, inter)):
            if k % 128 or w.size(-1) * 2 != k or scales.dtype != torch.float8_e4m3fn or scales.shape != (*w.shape[:-1], k // 16):
                raise ValueError("Expected packed E2M1 weights with E4M3 scales per 16 values")
    elif fp8 or w13_scale is not None or w2_scale is not None or w2.dtype == torch.float8_e4m3fn:
        if not fp8 or w2.dtype != w13.dtype or w13_scale is None or w2_scale is None:
            raise ValueError("MAGI-2 FP8 experts require both E4M3 weight tensors and their per-channel scales")
        for w, scales in ((w13, w13_scale), (w2, w2_scale)):
            if not w.is_contiguous() or not scales.is_contiguous() or scales.dtype != torch.float32 or scales.numel() != w.shape[0] * w.shape[1]:
                raise ValueError("MAGI-2 FP8 experts require contiguous weights and one FP32 scale per output channel")
        if w13.shape != (num_heads * num_experts, inter * 2, head_dim) or w2.shape != (num_heads * num_experts, head_dim, inter):
            raise ValueError("MAGI-2 FP8 expert weights do not match the local router shard")
        if head_dim % 128 or inter % 128:
            raise ValueError("MAGI-2 FP8 expert dimensions must be multiples of 128")
    if _is_real_cuda(tokens) and tokens.dtype == torch.bfloat16 and score_func == "sigmoid" and magi2_moe_ranked_supported(tokens.device, head_dim, inter):
        n_tok, h_local, _ = tokens.shape
        # Keep the routing chunk size identical across dtypes to limit scratch memory.
        max_h_bytes = int(float(os.environ.get("MAGI2_MOE_MAX_H_GB", "2.0")) * (1024**3))
        bytes_per_tok = max(1, h_local * top_k * inter * 2)
        chunk_tok = max(1024, max_h_bytes // bytes_per_tok)
        _log_attn_path_once("MoE path: ranked triton/gluon kernels")
        out = torch.empty_like(tokens) if n_tok > chunk_tok else None
        if not (fp8 or nvfp4):
            w13, w2 = w13.bfloat16(), w2.bfloat16()
        for start in range(0, n_tok, chunk_tok):
            tok_c = tokens[start : start + chunk_tok].contiguous()
            routed = magi2_route_tokens(tok_c, gate3, expert_bias, top_k, route_scale, route_norm, ROUTE_NORM_EPS, torch.int32)
            if routed is None:
                break
            ids, weights, ranks, counts = routed
            part = magi2_moe_bf16_ranked(tok_c.reshape(-1, head_dim), ids, ranks, counts, weights, w13, w2, w13_scale=w13_scale, w2_scale=w2_scale, activation_qmax=activation_qmax).view_as(tok_c)
            if out is None:
                return part
            out[start : start + chunk_tok] = part
            del part
        else:
            return out if out is not None else torch.empty_like(tokens)
    if fp8 or nvfp4:
        raise ValueError("MAGI-2 quantized routed experts require supported CUDA ranked routing with BF16 tokens and sigmoid scores")
    if (
        _HAS_MATE_MOE_GEMM
        and _is_real_cuda(tokens)
        and torch.version.cuda is None
        and tokens.dtype == torch.bfloat16
        and w13.dtype == torch.bfloat16
        and w2.dtype == torch.bfloat16
        and os.environ.get("MAGI2_MOE_MATE", "1") != "0"
    ):
        _log_attn_path_once("MoE path: MATE ragged_m_moe_gemm_16bit (MUSA BF16)")
        return _mh_moe_mate_bf16(tokens, gate_fp32, expert_bias, w13, w2, top_k, route_scale, route_norm, score_func, num_heads, num_experts)
    if tokens.device.type == "supa":
        _log_attn_path_once("MoE path: Biren BR166M grouped bmm (_mh_moe_biren_bmm)")
        return _mh_moe_biren_bmm(tokens, gate_fp32, expert_bias, w13, w2, top_k, route_scale, route_norm, score_func, num_heads, num_experts)
    _log_attn_path_once("MoE path: torch fallback (_mh_moe_torch_fallback)")
    return _mh_moe_torch_fallback(tokens, gate_fp32, expert_bias, w13, w2, top_k, route_scale, route_norm, score_func, num_heads, num_experts)


@magi2_mh_moe_ranked_op.register_fake
def _magi2_mh_moe_ranked_fake(
    tokens: torch.Tensor,
    gate3: torch.Tensor,
    gate_fp32: torch.Tensor,
    expert_bias: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    score_func: str,
    num_heads: int,
    num_experts: int,
    w13_scale: torch.Tensor | None = None,
    w2_scale: torch.Tensor | None = None,
    activation_qmax: float | None = None,
) -> torch.Tensor:
    return torch.empty_like(tokens)


@torch.library.custom_op("lightx2v::magi2_fp8_split", mutates_args=())
def magi2_fp8_split_op(h: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None, qmax: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expose the split projection and its reusable per-token quantization to Dynamo."""
    from lightx2v.common.ops.mm.fp8_f16_accum import fp8_f16_accum_linear

    return fp8_f16_accum_linear(h, weight, scale, bias, qmax, return_quantized=True)


@magi2_fp8_split_op.register_fake
def _magi2_fp8_split_fake(h, weight, scale, bias, qmax):
    return h.new_empty((h.shape[0], weight.shape[1])), h.new_empty(h.shape, dtype=torch.float8_e4m3fn), h.new_empty((h.shape[0],), dtype=torch.float32)


@torch.library.custom_op("lightx2v::magi2_ep_moe_overlapped", mutates_args=())
def magi2_ep_moe_overlapped_op(
    h_norm: torch.Tensor,
    moe_in: torch.Tensor,
    modality_ids: torch.Tensor,
    gate_fp32: torch.Tensor,
    expert_bias: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    merge_weight: torch.Tensor,
    shared_fc1_weight: torch.Tensor,
    shared_fc2_weight: torch.Tensor,
    mod_fc1_weights: Sequence[torch.Tensor],
    mod_fc2_weights: Sequence[torch.Tensor],
    num_heads: int,
    local_num_heads: int,
    num_experts: int,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    score_func: str,
    ep_group_key: int,
    overlap_ep: bool,
    mod_fc1_scales: Sequence[torch.Tensor],
    mod_fc2_scales: Sequence[torch.Tensor],
    w13_scale: torch.Tensor | None = None,
    w2_scale: torch.Tensor | None = None,
    merge_scale: torch.Tensor | None = None,
    shared_fc1_scale: torch.Tensor | None = None,
    shared_fc2_scale: torch.Tensor | None = None,
    activation_qmax: float | None = None,
    ep_quant_scheme: str | None = None,
    xq: torch.Tensor | None = None,
    xs: torch.Tensor | None = None,
    ep_chunk_size: int | None = None,
) -> torch.Tensor:
    ep_group = _get_process_group(ep_group_key)
    ep_size = 1 if ep_group is None else dist.get_world_size(ep_group)
    num_tokens = h_norm.shape[0]
    moe_hidden = moe_in.shape[1]
    head_dim = moe_hidden // num_heads
    gate3 = get_gate_bf16x3(gate_fp32) if magi2_moe_ranked_supported(moe_in.device, head_dim, w13.shape[1] // 2) else gate_fp32.new_empty(0)

    def _routed(owned: torch.Tensor) -> torch.Tensor:
        return magi2_mh_moe_ranked_op(owned, gate3, gate_fp32, expert_bias, w13, w2, top_k, route_scale, route_norm, score_func, local_num_heads, num_experts, w13_scale, w2_scale, activation_qmax)

    def _merge(x: torch.Tensor) -> torch.Tensor:
        if merge_scale is not None:
            if _is_fp8_blockwise(merge_weight, merge_scale):
                return fp8_mate_linear(x, merge_weight, merge_scale)
            return _fp8_linear(x, merge_weight, merge_scale, activation_qmax)
        return torch.mm(x.to(merge_weight.dtype), merge_weight)

    def _fc1(weight, scale, rows=slice(None)):
        if xq is None:
            return _fp8_linear(h_norm[rows], weight, scale, activation_qmax)
        from lightx2v.common.ops.mm.fp8_f16_accum import fp8_accum_gemm

        return fp8_accum_gemm()(xq[rows], weight, xs[rows], scale.float(), h_norm.dtype, None)

    def _shared() -> torch.Tensor:
        if shared_fc1_scale is not None:
            if _is_fp8_blockwise(shared_fc1_weight, shared_fc1_scale):
                gu = fp8_mate_linear(h_norm, shared_fc1_weight, shared_fc1_scale)
                hq, hs = swiglu7_fp8_1x128(gu)
                return _fp8_mate_gemm_prequant(hq, hs, shared_fc2_weight, shared_fc2_scale, h_norm.dtype)
            if xq is not None:
                return _shared_down(_fc1(shared_fc1_weight, shared_fc1_scale), shared_fc2_weight, shared_fc2_scale, activation_qmax)
            hidden = swiglu7_interleaved(_fc1(shared_fc1_weight, shared_fc1_scale))
            return _fp8_linear(hidden, shared_fc2_weight, shared_fc2_scale, activation_qmax)
        return torch.mm(swiglu7_interleaved(torch.mm(h_norm.to(shared_fc1_weight.dtype), shared_fc1_weight)), shared_fc2_weight)

    def _run_per_modality_shared() -> torch.Tensor:
        if mod_fc1_scales:
            if _is_fp8_blockwise(mod_fc1_weights[0], mod_fc1_scales[0]):
                gu = magi2_modality_fp8_blockwise_linear_op(h_norm, mod_fc1_weights, mod_fc1_scales, modality_ids)
                hq, hs = swiglu7_fp8_1x128(gu)
                return _modality_fp8_blockwise_gemm_prequant(hq, hs, mod_fc2_weights, mod_fc2_scales, modality_ids, h_norm.dtype)
            runs = cached_modality_runs(modality_ids)
            if xq is not None and len(runs) == 1:
                m = runs[0][2]
                return _shared_down(_fc1(mod_fc1_weights[m], mod_fc1_scales[m]), mod_fc2_weights[m], mod_fc2_scales[m], activation_qmax)
            parts = [_fc1(mod_fc1_weights[m], mod_fc1_scales[m], slice(i, i + n)) for i, n, m in runs]
            hidden = swiglu7_interleaved(parts[0] if len(parts) == 1 else torch.cat(parts))
            return magi2_modality_fp8_linear_op(hidden, mod_fc2_weights, mod_fc2_scales, modality_ids, activation_qmax)
        return magi2_modality_linear_op(
            swiglu7_interleaved(magi2_modality_linear_op(h_norm, mod_fc1_weights, modality_ids)),
            mod_fc2_weights,
            modality_ids,
        )

    if ep_size == 1:
        owned = moe_in.view(num_tokens, local_num_heads, head_dim)
        return _merge(_routed(owned).reshape(num_tokens, moe_hidden)) + _shared() + _run_per_modality_shared()

    from lightx2v.common.ops.attn.ulysses_a2a_quant import start_exchange

    # Decode return traffic directly into token-major slices, ready for merge.
    heads = moe_in.view(num_tokens, ep_size, local_num_heads, head_dim)
    full = torch.empty_like(heads)
    chunk = (ep_chunk_size or num_tokens) if overlap_ep else num_tokens
    chunks = heads.split(chunk)

    def dispatch(part):
        return start_exchange(part.transpose(0, 1), ep_group, ep_quant_scheme)

    receive = dispatch(chunks[0])
    if overlap_ep:
        agnostic = _shared()
    finish = None
    for i, part in enumerate(chunks):
        # Queue the next NCCL dispatch before waiting on the previous one.
        current = receive
        if i + 1 < len(chunks):
            receive = dispatch(chunks[i + 1])
        owned = current()
        if not overlap_ep:
            agnostic = _shared()
        routed = _routed(owned.view(-1, local_num_heads, head_dim))
        del owned
        if finish is not None:
            finish()
        target = full.narrow(0, i * chunk, len(part)).transpose(0, 1)
        finish = start_exchange(routed.view_as(target), ep_group, ep_quant_scheme, target=target)
        del routed
    if overlap_ep:
        per_mod = _run_per_modality_shared()
    finish()
    if not overlap_ep:
        per_mod = _run_per_modality_shared()
    return _merge(full.view(num_tokens, moe_hidden)) + agnostic + per_mod


@magi2_ep_moe_overlapped_op.register_fake
def _magi2_ep_moe_overlapped_fake(
    h_norm: torch.Tensor,
    moe_in: torch.Tensor,
    modality_ids: torch.Tensor,
    gate_fp32: torch.Tensor,
    expert_bias: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    merge_weight: torch.Tensor,
    shared_fc1_weight: torch.Tensor,
    shared_fc2_weight: torch.Tensor,
    mod_fc1_weights: Sequence[torch.Tensor],
    mod_fc2_weights: Sequence[torch.Tensor],
    num_heads: int,
    local_num_heads: int,
    num_experts: int,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    score_func: str,
    ep_group_key: int,
    overlap_ep: bool,
    mod_fc1_scales: Sequence[torch.Tensor],
    mod_fc2_scales: Sequence[torch.Tensor],
    w13_scale: torch.Tensor | None = None,
    w2_scale: torch.Tensor | None = None,
    merge_scale: torch.Tensor | None = None,
    shared_fc1_scale: torch.Tensor | None = None,
    shared_fc2_scale: torch.Tensor | None = None,
    activation_qmax: float | None = None,
    ep_quant_scheme: str | None = None,
    xq: torch.Tensor | None = None,
    xs: torch.Tensor | None = None,
    ep_chunk_size: int | None = None,
) -> torch.Tensor:
    return torch.empty_like(h_norm)


# ---------------------------------------------------------------------------
# 4. Fused mHC Operations
# ---------------------------------------------------------------------------


@triton.jit
def _mhc_rmsnorm_proj_kernel(
    streams_ptr,
    w_ptr,
    alpha_pre_ptr,
    bias_pre_ptr,
    gate_pre_ptr,
    h_post_ptr,
    h_res_ptr,
    T,
    matmul_scale,
    eps,
    K: tl.constexpr,
    NUM_STREAM: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    N_PAD: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    t = pid * BT + tl.arange(0, BT)
    tmask = t < T
    k_offs = tl.arange(0, BK)
    n_offs = tl.arange(0, N_PAD)
    acc = tl.zeros([BT, N_PAD], dtype=tl.float32)
    sum_sq = tl.zeros([BT], dtype=tl.float32)
    for k0 in tl.range(0, K, BK):
        xb = tl.load(streams_ptr + t[:, None] * K + k0 + k_offs[None, :], mask=tmask[:, None], other=0.0)
        xf = xb.to(tl.float32)
        sum_sq += tl.sum(xf * xf, axis=1)
        wb = tl.load(w_ptr + (k0 + k_offs[:, None]) * N_PAD + n_offs[None, :])
        acc = tl.dot(xb, wb, acc)
    inv_rms = tl.rsqrt(sum_sq * (1.0 / K) + eps)
    fused = acc * inv_rms[:, None]

    offs_n = tl.arange(0, NUM_STREAM)
    f_t = tl.reshape(fused, (BT, 8, NUM_STREAM))
    # Columns 0..3 -> h_pre (slice 0), columns 4..7 -> h_post (slice 1), columns 8..23 -> h_res.
    h_pre = tl.sum(tl.where((tl.arange(0, 8)[None, :, None] == 0), f_t, 0.0), axis=1)
    h_post = tl.sum(tl.where((tl.arange(0, 8)[None, :, None] == 1), f_t, 0.0), axis=1)
    a_pre = tl.load(alpha_pre_ptr)
    b_pre = tl.load(bias_pre_ptr + offs_n)
    gate_pre = tl.sigmoid(a_pre * matmul_scale * h_pre + b_pre[None, :])
    tl.store(gate_pre_ptr + t[:, None] * NUM_STREAM + offs_n[None, :], gate_pre, mask=tmask[:, None])
    tl.store(h_post_ptr + t[:, None] * NUM_STREAM + offs_n[None, :], h_post, mask=tmask[:, None])

    offs_res = tl.arange(0, NUM_STREAM * NUM_STREAM)
    res_mask = n_offs[:, None] == (8 + offs_res[None, :])
    h_res = tl.sum(tl.where(res_mask[None, :, :], fused[:, :, None], 0.0), axis=1)
    tl.store(h_res_ptr + t[:, None] * (NUM_STREAM * NUM_STREAM) + offs_res[None, :], h_res, mask=tmask[:, None])


@triton.jit
def _mhc_mix_input_rmsnorm_kernel(
    streams_ptr,
    gate_pre_ptr,
    out_nw_ptr,
    mod_ptr,
    out_ptr,
    hidden,
    eps,
    NUM_STREAM: tl.constexpr,
    out_num_modality: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < hidden
    acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    for j in tl.static_range(NUM_STREAM):
        g = tl.load(gate_pre_ptr + token * NUM_STREAM + j).to(streams_ptr.dtype.element_ty).to(tl.float32)
        s = tl.load(streams_ptr + (token * NUM_STREAM + j) * hidden + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        acc += g * s
    x_bf = acc.to(streams_ptr.dtype.element_ty)
    x_f = tl.where(mask_c, x_bf.to(tl.float32), 0.0)
    inv_rms = tl.rsqrt(tl.sum(x_f * x_f, axis=0) * (1.0 / hidden) + eps)
    if out_num_modality == 1:
        nw = tl.load(out_nw_ptr + offs_c, mask=mask_c, other=0.0)
    else:
        mod = tl.load(mod_ptr + token)
        nw = tl.load(out_nw_ptr + mod * hidden + offs_c, mask=mask_c, other=0.0)
    out = x_f * inv_rms * nw
    tl.store(out_ptr + token * hidden + offs_c, out.to(out_ptr.dtype.element_ty), mask=mask_c)


@triton.jit
def _mhc_sinkhorn_post_kernel(
    h_post_ptr,
    h_res_ptr,
    post_ptr,
    res_ptr,
    T,
    alpha_post_ptr,
    alpha_res_ptr,
    matmul_scale,
    bias_post_ptr,
    b_res_ptr,
    eps,
    ITERS: tl.constexpr,
    N: tl.constexpr,
    BT: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    t = pid * BT + tl.arange(0, BT)
    tmask = t < T
    offs_n = tl.arange(0, N)
    offs_nn = tl.arange(0, N * N)

    h_post = tl.load(h_post_ptr + t[:, None] * N + offs_n[None, :], mask=tmask[:, None], other=0.0)
    alpha_post = tl.load(alpha_post_ptr)
    b_post = tl.load(bias_post_ptr + offs_n)
    post = 2.0 * tl.sigmoid(alpha_post * matmul_scale * h_post + b_post[None, :])
    tl.store(post_ptr + t[:, None] * N + offs_n[None, :], post, mask=tmask[:, None])

    h_res = tl.load(h_res_ptr + t[:, None] * (N * N) + offs_nn[None, :], mask=tmask[:, None], other=0.0)
    alpha_res = tl.load(alpha_res_ptr)
    b_res = tl.load(b_res_ptr + offs_nn)
    h = alpha_res * matmul_scale * h_res + b_res[None, :]
    m = tl.exp(h - tl.max(h, axis=1)[:, None])
    m = tl.reshape(m, (BT, N, N))
    for _ in tl.static_range(ITERS):
        m = m / (tl.sum(m, axis=1)[:, None, :] + eps)
        m = m / (tl.sum(m, axis=2)[:, :, None] + eps)
    tl.store(res_ptr + t[:, None] * (N * N) + offs_nn[None, :], tl.reshape(m, (BT, N * N)), mask=tmask[:, None])


@triton.jit
def _mhc_mix_output_kernel(
    streams_ptr,
    block_out_ptr,
    post_ptr,
    res_ptr,
    out_ptr,
    hidden,
    NUM_STREAM: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    token = tl.program_id(0)
    offs_c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < hidden
    offs_n = tl.arange(0, NUM_STREAM)

    acc = tl.zeros([NUM_STREAM, BLOCK_C], dtype=tl.float32)
    for j in tl.static_range(NUM_STREAM):
        stream = tl.load(streams_ptr + (token * NUM_STREAM + j) * hidden + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        res = tl.load(res_ptr + token * NUM_STREAM * NUM_STREAM + offs_n * NUM_STREAM + j)
        acc += res[:, None] * stream[None, :]

    written = tl.load(block_out_ptr + token * hidden + offs_c, mask=mask_c, other=0.0)
    post = tl.load(post_ptr + token * NUM_STREAM + offs_n)
    acc += post[:, None] * written.to(tl.float32)[None, :]

    tl.store(
        out_ptr + (token * NUM_STREAM + offs_n[:, None]) * hidden + offs_c[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=mask_c[None, :],
    )


def _get_mhc_w_phi_pad(norm_weight: torch.Tensor, phi_fused: torch.Tensor, num_modality: int) -> torch.Tensor:
    k_dim, n_cols = phi_fused.shape
    key = (
        norm_weight.data_ptr(),
        getattr(norm_weight, "_version", 0),
        phi_fused.data_ptr(),
        getattr(phi_fused, "_version", 0),
        num_modality,
        phi_fused.device,
    )
    cached = _W_PHI_PAD_CACHE.get(phi_fused)
    if cached is not None and cached[0] == key:
        return cached[1]
    w_pad = torch.zeros((num_modality, k_dim, 32), dtype=torch.bfloat16, device=phi_fused.device)
    nw = norm_weight.float().view(num_modality, k_dim)
    phi_f = phi_fused.float()
    w_pad[:, :, :n_cols].copy_((nw.unsqueeze(-1) * phi_f.unsqueeze(0)).bfloat16())
    _W_PHI_PAD_CACHE[phi_fused] = (key, w_pad)
    return w_pad


@torch.library.custom_op("lightx2v::magi2_mhc_pre_norm_fused", mutates_args=())
def magi2_mhc_pre_norm_fused_op(
    streams: torch.Tensor,
    mhc_norm_weight: torch.Tensor,
    phi_fused: torch.Tensor,
    alpha_pre: torch.Tensor,
    bias_pre: torch.Tensor,
    matmul_scale: float,
    mhc_eps: float,
    out_norm_weight: torch.Tensor,
    out_norm_eps: float,
    modality_ids: torch.Tensor,
    mhc_num_modality: int,
    out_num_modality: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens, num_stream, hidden = streams.shape
    k_dim = num_stream * hidden
    w_phi_pad = _get_mhc_w_phi_pad(mhc_norm_weight, phi_fused, mhc_num_modality)
    block_c = triton.next_power_of_2(hidden)
    if not _is_real_cuda(streams) or num_stream != 4 or k_dim % 128 or streams.dtype != torch.bfloat16 or block_c > 8192:
        flat = streams.reshape(tokens, k_dim).float()
        rms = flat * torch.rsqrt(flat.pow(2).mean(-1, keepdim=True) + mhc_eps)
        n_cols = phi_fused.shape[1]
        w_f = w_phi_pad[:, :, :n_cols].float()
        if mhc_num_modality == 1:
            fused = torch.matmul(rms, w_f[0])
        else:
            fused = torch.empty((tokens, n_cols), dtype=torch.float32, device=streams.device)
            for start, count, mod in cached_modality_runs(modality_ids):
                fused[start : start + count] = torch.matmul(rms[start : start + count], w_f[mod])
        h_pre, h_post, h_res = torch.split(fused, [num_stream, num_stream, num_stream * num_stream], dim=-1)
        gate = torch.sigmoid(alpha_pre.float() * matmul_scale * h_pre + bias_pre.float())
        x_in = (gate.to(streams.dtype).unsqueeze(-1) * streams).sum(dim=1)
        xf = x_in.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + out_norm_eps)
        if out_num_modality == 1:
            x_norm = (xf * out_norm_weight.float()).to(streams.dtype)
        else:
            w2 = out_norm_weight.float().view(out_num_modality, hidden).index_select(0, modality_ids)
            x_norm = (xf * w2).to(streams.dtype)
        return x_norm, h_post.clone(), h_res.view(tokens, num_stream, num_stream).clone()

    if not streams.is_contiguous():
        streams = streams.contiguous()
    dev = streams.device
    gate_pre = _get_staging_buffer(("mhc_gpre", dev.index), (tokens, num_stream), torch.float32, dev)
    h_post = torch.empty((tokens, num_stream), dtype=torch.float32, device=dev)
    h_res = torch.empty((tokens, num_stream, num_stream), dtype=torch.float32, device=dev)
    x_norm = torch.empty((tokens, hidden), dtype=streams.dtype, device=dev)

    alpha_pre_f = alpha_pre.float().contiguous()
    bias_pre_f = bias_pre.float().contiguous()
    bt = 64
    if mhc_num_modality == 1:
        _mhc_rmsnorm_proj_kernel[(triton.cdiv(tokens, bt),)](
            streams,
            w_phi_pad[0],
            alpha_pre_f,
            bias_pre_f,
            gate_pre,
            h_post,
            h_res,
            tokens,
            matmul_scale,
            mhc_eps,
            K=k_dim,
            NUM_STREAM=num_stream,
            BT=bt,
            BK=128,
            N_PAD=32,
            num_warps=8,
        )
    else:
        for start, count, mod in cached_modality_runs(modality_ids):
            _mhc_rmsnorm_proj_kernel[(triton.cdiv(count, bt),)](
                streams[start:],
                w_phi_pad[mod],
                alpha_pre_f,
                bias_pre_f,
                gate_pre[start:],
                h_post[start:],
                h_res[start:],
                count,
                matmul_scale,
                mhc_eps,
                K=k_dim,
                NUM_STREAM=num_stream,
                BT=bt,
                BK=128,
                N_PAD=32,
                num_warps=8,
            )

    _mhc_mix_input_rmsnorm_kernel[(tokens,)](
        streams,
        gate_pre,
        out_norm_weight.float().contiguous(),
        modality_ids.contiguous(),
        x_norm,
        hidden,
        out_norm_eps,
        NUM_STREAM=num_stream,
        out_num_modality=out_num_modality,
        BLOCK_C=block_c,
        num_warps=8,
    )
    return x_norm, h_post, h_res


@magi2_mhc_pre_norm_fused_op.register_fake
def _magi2_mhc_pre_norm_fused_fake(
    streams: torch.Tensor,
    mhc_norm_weight: torch.Tensor,
    phi_fused: torch.Tensor,
    alpha_pre: torch.Tensor,
    bias_pre: torch.Tensor,
    matmul_scale: float,
    mhc_eps: float,
    out_norm_weight: torch.Tensor,
    out_norm_eps: float,
    modality_ids: torch.Tensor,
    mhc_num_modality: int,
    out_num_modality: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens, num_stream, hidden = streams.shape
    return (
        streams.new_empty((tokens, hidden)),
        streams.new_empty((tokens, num_stream), dtype=torch.float32),
        streams.new_empty((tokens, num_stream, num_stream), dtype=torch.float32),
    )


@torch.library.custom_op("lightx2v::magi2_mhc_sinkhorn_mix_output", mutates_args=())
def magi2_mhc_sinkhorn_mix_output_op(
    streams: torch.Tensor,
    block_out: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
    alpha_post: torch.Tensor,
    bias_post: torch.Tensor,
    alpha_res: torch.Tensor,
    bias_res: torch.Tensor,
    matmul_scale: float,
    sinkhorn_iters: int,
    eps: float,
) -> torch.Tensor:
    tokens, num_stream, hidden = streams.shape
    if not _is_real_cuda(streams) or num_stream != 4:
        post = 2.0 * torch.sigmoid(alpha_post * matmul_scale * h_post + bias_post)
        h = alpha_res * matmul_scale * h_res.float() + bias_res
        m = torch.exp(h - h.amax(dim=(-2, -1), keepdim=True))
        for _ in range(sinkhorn_iters):
            m = m / (m.sum(dim=-2, keepdim=True) + eps)
            m = m / (m.sum(dim=-1, keepdim=True) + eps)
        mixed = (m.to(streams.dtype).unsqueeze(-1) * streams.unsqueeze(1)).sum(dim=2)
        written = post.to(streams.dtype).unsqueeze(-1) * block_out.unsqueeze(1)
        return mixed + written

    if not streams.is_contiguous():
        streams = streams.contiguous()
    if not block_out.is_contiguous():
        block_out = block_out.contiguous()
    dev = streams.device
    post = _get_staging_buffer(("mhc_post", dev.index), (tokens, num_stream), torch.float32, dev)
    res = _get_staging_buffer(("mhc_res", dev.index), (tokens, num_stream, num_stream), torch.float32, dev)
    _mhc_sinkhorn_post_kernel[(triton.cdiv(tokens, 64),)](
        h_post.contiguous(),
        h_res.contiguous(),
        post,
        res,
        tokens,
        alpha_post.float().contiguous(),
        alpha_res.float().contiguous(),
        matmul_scale,
        bias_post.float().contiguous(),
        bias_res.float().contiguous().view(-1),
        eps,
        ITERS=sinkhorn_iters,
        N=num_stream,
        BT=64,
        num_warps=4,
    )
    out = torch.empty(streams.shape, dtype=streams.dtype, device=dev)
    block_c = min(1024, triton.next_power_of_2(hidden))
    _mhc_mix_output_kernel[(tokens, triton.cdiv(hidden, block_c))](
        streams,
        block_out,
        post,
        res,
        out,
        hidden,
        NUM_STREAM=num_stream,
        BLOCK_C=block_c,
        num_warps=8,
    )
    return out


@magi2_mhc_sinkhorn_mix_output_op.register_fake
def _magi2_mhc_sinkhorn_mix_output_fake(
    streams: torch.Tensor,
    block_out: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
    alpha_post: torch.Tensor,
    bias_post: torch.Tensor,
    alpha_res: torch.Tensor,
    bias_res: torch.Tensor,
    matmul_scale: float,
    sinkhorn_iters: int,
    eps: float,
) -> torch.Tensor:
    return torch.empty_like(streams)


# ---------------------------------------------------------------------------
# 4b. Official MAGI-2 4-Stream mHC (Unscaled RMSNorm + Grouped Proj + Row-Softmax Sinkhorn)
# ---------------------------------------------------------------------------


@triton.jit
def _magi2_v2_mhc_rmsnorm_proj_kernel(
    streams_ptr,
    w_hi_ptr,
    w_lo_ptr,
    bias_ptr,
    gate_pre_ptr,
    h_post_ptr,
    h_res_ptr,
    T,
    eps,
    K: tl.constexpr,
    NUM_STREAM: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    N_PAD: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    t = pid * BT + tl.arange(0, BT)
    tmask = t < T
    k_offs = tl.arange(0, BK)
    n_offs = tl.arange(0, N_PAD)
    acc = tl.zeros([BT, N_PAD], dtype=tl.float32)
    sum_sq = tl.zeros([BT], dtype=tl.float32)
    for k0 in tl.range(0, K, BK):
        xb = tl.load(streams_ptr + t[:, None] * K + k0 + k_offs[None, :], mask=tmask[:, None], other=0.0)
        xf = xb.to(tl.float32)
        sum_sq += tl.sum(xf * xf, axis=1)
        w0 = tl.load(w_hi_ptr + (k0 + k_offs[:, None]) * N_PAD + n_offs[None, :])
        w1 = tl.load(w_lo_ptr + (k0 + k_offs[:, None]) * N_PAD + n_offs[None, :])
        acc = tl.dot(xb, w0, acc)
        acc = tl.dot(xb, w1, acc)
    inv_rms = tl.rsqrt(sum_sq * (1.0 / K) + eps)
    fused = acc * inv_rms[:, None]

    offs_n = tl.arange(0, NUM_STREAM)
    f_t = tl.reshape(fused, (BT, 8, NUM_STREAM))
    h_pre = tl.sum(tl.where((tl.arange(0, 8)[None, :, None] == 0), f_t, 0.0), axis=1)
    h_post = tl.sum(tl.where((tl.arange(0, 8)[None, :, None] == 1), f_t, 0.0), axis=1)
    b_pre = tl.load(bias_ptr + offs_n)
    b_post = tl.load(bias_ptr + NUM_STREAM + offs_n)
    gate_pre = tl.sigmoid(h_pre + b_pre[None, :])
    tl.store(gate_pre_ptr + t[:, None] * NUM_STREAM + offs_n[None, :], gate_pre, mask=tmask[:, None])
    tl.store(h_post_ptr + t[:, None] * NUM_STREAM + offs_n[None, :], h_post + b_post[None, :], mask=tmask[:, None])

    offs_res = tl.arange(0, NUM_STREAM * NUM_STREAM)
    res_mask = n_offs[:, None] == (2 * NUM_STREAM + offs_res[None, :])
    h_res = tl.sum(tl.where(res_mask[None, :, :], fused[:, :, None], 0.0), axis=1)
    b_res = tl.load(bias_ptr + 2 * NUM_STREAM + offs_res)
    tl.store(h_res_ptr + t[:, None] * (NUM_STREAM * NUM_STREAM) + offs_res[None, :], h_res + b_res[None, :], mask=tmask[:, None])


@triton.jit
def _magi2_v2_mhc_sinkhorn_post_kernel(
    h_post_ptr,
    h_res_ptr,
    post_ptr,
    res_ptr,
    T,
    eps,
    ITERS: tl.constexpr,
    N: tl.constexpr,
    BT: tl.constexpr,
    ROUND_BF16: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    t = pid * BT + tl.arange(0, BT)
    tmask = t < T
    offs_n = tl.arange(0, N)
    offs_nn = tl.arange(0, N * N)

    h_post = tl.load(h_post_ptr + t[:, None] * N + offs_n[None, :], mask=tmask[:, None], other=0.0)
    post = 2.0 * tl.sigmoid(h_post)
    if ROUND_BF16:
        post = post.to(tl.bfloat16).to(tl.float32)
    tl.store(post_ptr + t[:, None] * N + offs_n[None, :], post, mask=tmask[:, None])

    h_res = tl.load(h_res_ptr + t[:, None] * (N * N) + offs_nn[None, :], mask=tmask[:, None], other=0.0)
    r = tl.reshape(h_res, (BT, N, N))
    r_max = tl.max(r, axis=2)[:, :, None]
    exp_r = tl.exp(r - r_max)
    m = exp_r / tl.sum(exp_r, axis=2)[:, :, None] + eps
    for _ in tl.static_range(ITERS):
        m = m / (tl.sum(m, axis=1)[:, None, :] + eps)
        m = m / (tl.sum(m, axis=2)[:, :, None] + eps)
    if ROUND_BF16:
        m = m.to(tl.bfloat16).to(tl.float32)
    tl.store(res_ptr + t[:, None] * (N * N) + offs_nn[None, :], tl.reshape(m, (BT, N * N)), mask=tmask[:, None])


def _get_v2_mhc_w_pad(proj_weight: torch.Tensor, num_modality: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack FP32 mHC proj weight [M * 24, K] -> (w_hi, w_lo) each [M, K, 32] bf16 (exact FP32-precision split)."""
    total_out, k_dim = proj_weight.shape
    n_cols = total_out // num_modality
    try:
        ver = proj_weight._version
    except RuntimeError:
        ver = 0
    key = (proj_weight.data_ptr(), ver, num_modality, proj_weight.device)
    # Offload overwrites slot weights. Capture the conversion itself on every replay.
    capturing = _is_stream_capturing(modality_ids)
    cached = _V2_MHC_W_PAD_CACHE.get(proj_weight)
    if not capturing and cached is not None and cached[0] == key:
        return cached[1]
    w_t = proj_weight.float().view(num_modality, n_cols, k_dim).transpose(1, 2)
    w_hi = torch.zeros((num_modality, k_dim, 32), dtype=torch.bfloat16, device=proj_weight.device)
    w_lo = torch.zeros((num_modality, k_dim, 32), dtype=torch.bfloat16, device=proj_weight.device)
    hi = w_t.bfloat16()
    lo = (w_t - hi.float()).bfloat16()
    w_hi[:, :, :n_cols].copy_(hi)
    w_lo[:, :, :n_cols].copy_(lo)
    pair = (w_hi, w_lo)
    if not capturing:
        _V2_MHC_W_PAD_CACHE[proj_weight] = (key, pair)
    return pair


@torch.library.custom_op("lightx2v::magi2_v2_mhc_pre_norm_fused", mutates_args=())
def magi2_v2_mhc_pre_norm_fused_op(
    streams: torch.Tensor,
    proj_weight: torch.Tensor,
    bias: torch.Tensor,
    mhc_eps: float,
    out_norm_weight: torch.Tensor,
    out_norm_eps: float,
    modality_ids: torch.Tensor,
    mhc_num_modality: int,
    out_num_modality: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens, num_stream, hidden = streams.shape
    k_dim = num_stream * hidden
    block_c = triton.next_power_of_2(hidden)
    if not _is_real_cuda(streams) or num_stream != 4 or k_dim % 128 or streams.dtype != torch.bfloat16 or block_c > 8192:
        flat = streams.reshape(tokens, k_dim).float()
        rms = flat * torch.rsqrt(flat.pow(2).mean(-1, keepdim=True) + mhc_eps)
        n_cols = proj_weight.shape[0] // mhc_num_modality
        w_f = proj_weight.float().view(mhc_num_modality, n_cols, k_dim)
        if mhc_num_modality == 1:
            fused = F.linear(rms, w_f[0]) + bias.float()
        else:
            fused = torch.empty((tokens, n_cols), dtype=torch.float32, device=streams.device)
            for start, count, mod in cached_modality_runs(modality_ids):
                fused[start : start + count] = F.linear(rms[start : start + count], w_f[mod]) + bias.float()
        h_pre, h_post, h_res = torch.split(fused, [num_stream, num_stream, num_stream * num_stream], dim=-1)
        gate = torch.sigmoid(h_pre).to(streams.dtype).float()
        x_in = (gate.unsqueeze(-1) * streams.float()).sum(dim=1).to(streams.dtype)
        xf = x_in.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + out_norm_eps)
        if out_num_modality == 1:
            x_norm = (xf * out_norm_weight.float()).to(streams.dtype)
        else:
            w2 = out_norm_weight.float().view(out_num_modality, hidden).index_select(0, modality_ids)
            x_norm = (xf * w2).to(streams.dtype)
        return x_norm, h_post.clone(), h_res.view(tokens, num_stream, num_stream).clone()

    if not streams.is_contiguous():
        streams = streams.contiguous()
    w_hi, w_lo = _get_v2_mhc_w_pad(proj_weight, mhc_num_modality)
    dev = streams.device
    gate_pre = _get_staging_buffer(("v2_mhc_gpre", dev.index), (tokens, num_stream), torch.float32, dev)
    h_post = torch.empty((tokens, num_stream), dtype=torch.float32, device=dev)
    h_res = torch.empty((tokens, num_stream, num_stream), dtype=torch.float32, device=dev)
    x_norm = torch.empty((tokens, hidden), dtype=streams.dtype, device=dev)
    bias_f = bias.float().contiguous()
    bt = 64

    if mhc_num_modality == 1:
        _magi2_v2_mhc_rmsnorm_proj_kernel[(triton.cdiv(tokens, bt),)](
            streams,
            w_hi[0],
            w_lo[0],
            bias_f,
            gate_pre,
            h_post,
            h_res,
            tokens,
            mhc_eps,
            K=k_dim,
            NUM_STREAM=num_stream,
            BT=bt,
            BK=128,
            N_PAD=32,
            num_warps=8,
        )
    else:
        for start, count, mod in cached_modality_runs(modality_ids):
            _magi2_v2_mhc_rmsnorm_proj_kernel[(triton.cdiv(count, bt),)](
                streams[start:],
                w_hi[mod],
                w_lo[mod],
                bias_f,
                gate_pre[start:],
                h_post[start:],
                h_res[start:],
                count,
                mhc_eps,
                K=k_dim,
                NUM_STREAM=num_stream,
                BT=bt,
                BK=128,
                N_PAD=32,
                num_warps=8,
            )

    _mhc_mix_input_rmsnorm_kernel[(tokens,)](
        streams,
        gate_pre,
        out_norm_weight.float().contiguous(),
        modality_ids.contiguous(),
        x_norm,
        hidden,
        out_norm_eps,
        NUM_STREAM=num_stream,
        out_num_modality=out_num_modality,
        BLOCK_C=block_c,
        num_warps=8,
    )
    return x_norm, h_post, h_res


@magi2_v2_mhc_pre_norm_fused_op.register_fake
def _magi2_v2_mhc_pre_norm_fused_fake(
    streams: torch.Tensor,
    proj_weight: torch.Tensor,
    bias: torch.Tensor,
    mhc_eps: float,
    out_norm_weight: torch.Tensor,
    out_norm_eps: float,
    modality_ids: torch.Tensor,
    mhc_num_modality: int,
    out_num_modality: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens, num_stream, hidden = streams.shape
    return (
        streams.new_empty((tokens, hidden)),
        streams.new_empty((tokens, num_stream), dtype=torch.float32),
        streams.new_empty((tokens, num_stream, num_stream), dtype=torch.float32),
    )


@torch.library.custom_op("lightx2v::magi2_v2_mhc_sinkhorn_mix_output", mutates_args=())
def magi2_v2_mhc_sinkhorn_mix_output_op(
    streams: torch.Tensor,
    block_out: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
    sinkhorn_iters: int,
    eps: float,
) -> torch.Tensor:
    return mix_residual_streams(streams, block_out, h_post, h_res, sinkhorn_iters, eps)


def mix_residual_streams(streams, block_out, h_post, h_res, sinkhorn_iters, eps, *, inplace=False):
    # One program reads all four streams for its own token and channel tile before writing.
    tokens, num_stream, hidden = streams.shape
    if not _is_real_cuda(streams) or num_stream != 4:
        post = (2.0 * torch.sigmoid(h_post.float())).to(streams.dtype).float()
        m = torch.softmax(h_res.float().view(tokens, num_stream, num_stream), dim=-1) + eps
        for _ in range(sinkhorn_iters):
            m = m / (m.sum(dim=-2, keepdim=True) + eps)
            m = m / (m.sum(dim=-1, keepdim=True) + eps)
        m = m.to(streams.dtype).float()
        mixed = (m.unsqueeze(-1) * streams.float().unsqueeze(1)).sum(dim=2)
        written = post.unsqueeze(-1) * block_out.float().unsqueeze(1)
        return (mixed + written).to(streams.dtype)

    if not streams.is_contiguous():
        streams = streams.contiguous()
    if not block_out.is_contiguous():
        block_out = block_out.contiguous()
    dev = streams.device
    post = _get_staging_buffer(("v2_mhc_post", dev.index), (tokens, num_stream), torch.float32, dev)
    res = _get_staging_buffer(("v2_mhc_res", dev.index), (tokens, num_stream, num_stream), torch.float32, dev)
    _magi2_v2_mhc_sinkhorn_post_kernel[(triton.cdiv(tokens, 64),)](
        h_post.contiguous(),
        h_res.contiguous(),
        post,
        res,
        tokens,
        eps,
        ITERS=sinkhorn_iters,
        N=num_stream,
        BT=64,
        ROUND_BF16=(streams.dtype == torch.bfloat16),
        num_warps=4,
    )
    out = streams if inplace else torch.empty_like(streams)
    block_c = min(1024, triton.next_power_of_2(hidden))
    _mhc_mix_output_kernel[(tokens, triton.cdiv(hidden, block_c))](
        streams,
        block_out,
        post,
        res,
        out,
        hidden,
        NUM_STREAM=num_stream,
        BLOCK_C=block_c,
        num_warps=8,
    )
    return out


@magi2_v2_mhc_sinkhorn_mix_output_op.register_fake
def _magi2_v2_mhc_sinkhorn_mix_output_fake(
    streams: torch.Tensor,
    block_out: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
    sinkhorn_iters: int,
    eps: float,
) -> torch.Tensor:
    return torch.empty_like(streams)


# ---------------------------------------------------------------------------
# 5. Ulysses SP + Attention (FA3 Sink Attention & FFA Local Block-Window)
# ---------------------------------------------------------------------------


@torch.library.custom_op("lightx2v::magi2_qkvg_linear", mutates_args=())
def magi2_qkvg_linear_op(
    x: torch.Tensor,
    qkv_weight: torch.Tensor,
    g_weight: torch.Tensor,
) -> torch.Tensor:
    key = (
        qkv_weight.data_ptr(),
        getattr(qkv_weight, "_version", 0),
        g_weight.data_ptr(),
        getattr(g_weight, "_version", 0),
        qkv_weight.device,
    )
    cached = _QKV_G_FUSED_CACHE.get(qkv_weight)
    if cached is not None and cached[0] == key:
        w_fused = cached[1]
    else:
        w_fused = torch.cat((qkv_weight, g_weight), dim=0).contiguous()
        _QKV_G_FUSED_CACHE[qkv_weight] = (key, w_fused)
    return F.linear(x.to(w_fused.dtype), w_fused)


@magi2_qkvg_linear_op.register_fake
def _magi2_qkvg_linear_fake(
    x: torch.Tensor,
    qkv_weight: torch.Tensor,
    g_weight: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], qkv_weight.shape[0] + g_weight.shape[0]), dtype=qkv_weight.dtype)


def _sp_exchange(send, group, quant_scheme):
    if quant_scheme:
        from lightx2v.common.ops.attn.ulysses_a2a_quant import quantized_all_to_all

        return quantized_all_to_all(send, group, quant_scheme)
    if send.device.type == "supa" and send.dim() > 2:
        orig_shape = send.shape
        world = orig_shape[0]
        send_2d = torch.empty((world, send.numel() // world), dtype=send.dtype, device=send.device)
        send_2d.copy_(send.contiguous().view(world, -1))
        recv_2d = torch.empty_like(send_2d)
        dist.all_to_all_single(recv_2d, send_2d, group=group)
        return recv_2d.view(orig_shape)
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=group)
    return recv


def _ulysses_packed_qkv_a2a(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sp_group: dist.ProcessGroup,
    quant_scheme: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """All-to-all packed Q/K/V `[S_local, H, D] -> [S_full, H_local, D]` using one collective."""
    sp_size = dist.get_world_size(sp_group)
    seq_local, num_q, head_dim = q.shape
    _, num_kv, _ = k.shape
    local_q = num_q // sp_size
    local_kv = num_kv // sp_size
    total_local_heads = local_q + 2 * local_kv

    send_buf = q.new_empty((sp_size, seq_local, total_local_heads, head_dim))
    send_buf[:, :, :local_q, :].copy_(q.view(seq_local, sp_size, local_q, head_dim).permute(1, 0, 2, 3))
    send_buf[:, :, local_q : local_q + local_kv, :].copy_(k.view(seq_local, sp_size, local_kv, head_dim).permute(1, 0, 2, 3))
    send_buf[:, :, local_q + local_kv :, :].copy_(v.view(seq_local, sp_size, local_kv, head_dim).permute(1, 0, 2, 3))

    recv_buf = _sp_exchange(send_buf, sp_group, quant_scheme)
    del send_buf

    flat = recv_buf.view(sp_size * seq_local, total_local_heads, head_dim)
    return flat[:, :local_q, :].contiguous(), flat[:, local_q : local_q + local_kv, :].contiguous(), flat[:, local_q + local_kv :, :].contiguous()


def _ulysses_out_a2a(out: torch.Tensor, sp_group: dist.ProcessGroup, quant_scheme: str | None = None) -> torch.Tensor:
    """All-to-all attention output `[S_full, H_local, D] -> [S_local, H, D]`."""
    sp_size = dist.get_world_size(sp_group)
    seq_full, local_h, head_dim = out.shape
    seq_local = seq_full // sp_size
    send_buf = out.view(sp_size, seq_local, local_h, head_dim).contiguous()
    recv_buf = _sp_exchange(send_buf, sp_group, quant_scheme)
    return recv_buf.permute(1, 0, 2, 3).contiguous().view(seq_local, sp_size * local_h, head_dim)


@triton.jit
def _qknorm_rope_pack_kernel(
    qkv_ptr,
    qn_w_ptr,
    kn_w_ptr,
    rope_ptr,
    mod_ptr,
    out_ptr,
    T,
    qkv_stride_t: tl.int64,
    eps,
    num_q: tl.constexpr,
    num_kv: tl.constexpr,
    sp_size: tl.constexpr,
    local_q: tl.constexpr,
    local_kv: tl.constexpr,
    num_modality: tl.constexpr,
    D: tl.constexpr,
    ROT_D: tl.constexpr,
    BT: tl.constexpr,
):
    h = tl.program_id(0)
    t = tl.program_id(1).to(tl.int64) * BT + tl.arange(0, BT)
    tmask = t < T

    local_heads: tl.constexpr = local_q + 2 * local_kv
    HALF_ROT: tl.constexpr = ROT_D // 2

    if h < num_q:
        sp_r = h // local_q
        dest_h = h % local_q
    elif h < num_q + num_kv:
        hk = h - num_q
        sp_r = hk // local_kv
        dest_h = local_q + (hk % local_kv)
    else:
        hv = h - num_q - num_kv
        sp_r = hv // local_kv
        dest_h = local_q + local_kv + (hv % local_kv)

    src_base = t * qkv_stride_t + h * D
    dst_base = ((sp_r * T + t) * local_heads + dest_h) * D

    if h >= num_q + num_kv:
        d_full = tl.arange(0, D)
        val = tl.load(qkv_ptr + src_base[:, None] + d_full[None, :], mask=tmask[:, None])
        tl.store(out_ptr + dst_base[:, None] + d_full[None, :], val, mask=tmask[:, None])
        return

    PASS_D: tl.constexpr = D - ROT_D
    d64 = tl.arange(0, 64)
    d_pass = tl.arange(0, 64)
    m_rot = tmask[:, None] & (d64[None, :] < HALF_ROT)
    m_pass = tmask[:, None] & (d_pass[None, :] < PASS_D)

    a = tl.load(qkv_ptr + src_base[:, None] + d64[None, :], mask=m_rot, other=0.0).to(tl.float32)
    b = tl.load(qkv_ptr + src_base[:, None] + HALF_ROT + d64[None, :], mask=m_rot, other=0.0).to(tl.float32)
    c = tl.load(qkv_ptr + src_base[:, None] + ROT_D + d_pass[None, :], mask=m_pass, other=0.0).to(tl.float32)

    sum_sq = tl.sum(a * a, axis=1) + tl.sum(b * b, axis=1) + tl.sum(c * c, axis=1)
    inv_rms = tl.rsqrt(sum_sq * (1.0 / D) + eps)

    nw_ptr = qn_w_ptr if h < num_q else kn_w_ptr
    if num_modality == 1:
        nw_a = tl.load(nw_ptr + d64, mask=d64 < HALF_ROT, other=0.0)[None, :]
        nw_b = tl.load(nw_ptr + HALF_ROT + d64, mask=d64 < HALF_ROT, other=0.0)[None, :]
        nw_c = tl.load(nw_ptr + ROT_D + d_pass, mask=d_pass < PASS_D, other=0.0)[None, :]
    else:
        mod = tl.load(mod_ptr + t, mask=tmask, other=0)
        nw_base = mod[:, None] * D
        nw_a = tl.load(nw_ptr + nw_base + d64[None, :], mask=m_rot, other=0.0)
        nw_b = tl.load(nw_ptr + nw_base + HALF_ROT + d64[None, :], mask=m_rot, other=0.0)
        nw_c = tl.load(nw_ptr + nw_base + ROT_D + d_pass[None, :], mask=m_pass, other=0.0)

    na = a * inv_rms[:, None] * nw_a
    nb = b * inv_rms[:, None] * nw_b
    nc = c * inv_rms[:, None] * nw_c

    sin = tl.load(rope_ptr + t[:, None] * ROT_D + d64[None, :], mask=m_rot, other=0.0)
    cos = tl.load(rope_ptr + t[:, None] * ROT_D + HALF_ROT + d64[None, :], mask=m_rot, other=1.0)

    out_a = na * cos - nb * sin
    out_b = nb * cos + na * sin
    tl.store(out_ptr + dst_base[:, None] + d64[None, :], out_a.to(out_ptr.dtype.element_ty), mask=m_rot)
    tl.store(out_ptr + dst_base[:, None] + HALF_ROT + d64[None, :], out_b.to(out_ptr.dtype.element_ty), mask=m_rot)
    tl.store(out_ptr + dst_base[:, None] + ROT_D + d_pass[None, :], nc.to(out_ptr.dtype.element_ty), mask=m_pass)


@triton.jit
def _unpack_qkv_kernel(
    recv_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    S,
    local_q: tl.constexpr,
    local_kv: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
):
    lh = tl.program_id(0)
    s = tl.program_id(1).to(tl.int64) * BT + tl.arange(0, BT)
    smask = s < S
    d = tl.arange(0, D)
    local_heads: tl.constexpr = local_q + 2 * local_kv
    x = tl.load(recv_ptr + (s[:, None] * local_heads + lh) * D + d[None, :], mask=smask[:, None])
    if lh < local_q:
        tl.store(q_ptr + (s[:, None] * local_q + lh) * D + d[None, :], x, mask=smask[:, None])
    elif lh < local_q + local_kv:
        lk = lh - local_q
        tl.store(k_ptr + (s[:, None] * local_kv + lk) * D + d[None, :], x, mask=smask[:, None])
    else:
        lv = lh - local_q - local_kv
        tl.store(v_ptr + (s[:, None] * local_kv + lv) * D + d[None, :], x, mask=smask[:, None])


@triton.jit
def _unpack_out_gate_kernel(
    recv_ptr,
    gate_ptr,
    out_ptr,
    T,
    gate_stride_t: tl.int64,
    sp_size: tl.constexpr,
    local_h: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
):
    h = tl.program_id(0)
    t = tl.program_id(1).to(tl.int64) * BT + tl.arange(0, BT)
    tmask = t < T
    d = tl.arange(0, D)
    num_q: tl.constexpr = sp_size * local_h
    sp_r = h // local_h
    lh = h % local_h
    x = tl.load(recv_ptr + (((sp_r * T + t[:, None]) * local_h + lh) * D) + d[None, :], mask=tmask[:, None], other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + t * gate_stride_t + h, mask=tmask, other=0.0).to(tl.float32)
    val = x * tl.sigmoid(g)[:, None]
    tl.store(out_ptr + (t[:, None] * num_q + h) * D + d[None, :], val.to(out_ptr.dtype.element_ty), mask=tmask[:, None])


def _qknorm_rope_pack_torch_fallback(
    qkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope: torch.Tensor,
    modality_ids: torch.Tensor,
    num_modality: int,
    num_q: int,
    num_kv: int,
    head_dim: int,
    eps: float,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens = qkv.shape[0]
    q, k, v = qkv.split([num_q * head_dim, num_kv * head_dim, num_kv * head_dim], dim=-1)
    q = q.view(tokens, num_q, head_dim).float()
    k = k.view(tokens, num_kv, head_dim).float()
    v = v.view(tokens, num_kv, head_dim)

    def _norm(x, w):
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        if num_modality == 1:
            return x * w.float()
        w2 = w.float().view(num_modality, head_dim).index_select(0, modality_ids)
        return x * w2.unsqueeze(1)

    q = _norm(q, q_norm_w)
    k = _norm(k, k_norm_w)
    sin, cos = rope.tensor_split(2, -1)
    rotary_dim = cos.shape[-1] * 2
    cos2 = cos.repeat(1, 2).unsqueeze(1)
    sin2 = sin.repeat(1, 2).unsqueeze(1)

    def _rope(x):
        r, p = x[..., :rotary_dim], x[..., rotary_dim:]
        f, s = r.chunk(2, dim=-1)
        out = r * cos2 + torch.cat((-s, f), dim=-1) * sin2
        return (torch.cat((out, p), dim=-1) if p.numel() else out).to(out_dtype)

    return _rope(q), _rope(k), v.to(out_dtype)


def _pack_sp_heads(qkv, q_norm_w, k_norm_w, rope, modality_ids, num_modality, num_q, num_kv, head_dim, eps, sp_size):
    seq_local = qkv.size(0)
    rot_d = rope.size(-1)
    local_q = num_q // sp_size
    local_kv = num_kv // sp_size
    total_local_heads = local_q + 2 * local_kv
    send_buf = qkv.new_empty((sp_size, seq_local, total_local_heads, head_dim))
    _qknorm_rope_pack_kernel[(num_q + 2 * num_kv, triton.cdiv(seq_local, 16))](
        qkv,
        q_norm_w.contiguous(),
        k_norm_w.contiguous(),
        rope.contiguous(),
        modality_ids.contiguous(),
        send_buf,
        seq_local,
        qkv.stride(0),
        eps,
        num_q=num_q,
        num_kv=num_kv,
        sp_size=sp_size,
        local_q=local_q,
        local_kv=local_kv,
        num_modality=num_modality,
        D=head_dim,
        ROT_D=rot_d,
        BT=16,
        num_warps=4,
    )
    return send_buf


def _fused_qknorm_rope_sp_prep(
    qkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope: torch.Tensor,
    modality_ids: torch.Tensor,
    num_modality: int,
    num_q: int,
    num_kv: int,
    head_dim: int,
    eps: float,
    sp_group: dist.ProcessGroup | None,
    quant_scheme: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sp_size = 1 if sp_group is None else dist.get_world_size(sp_group)
    seq_local = qkv.shape[0]
    rot_d = rope.shape[-1]
    if not _is_real_cuda(qkv) or head_dim != 128 or rot_d % 2 != 0 or rot_d // 2 > 64 or head_dim - rot_d < 0 or head_dim - rot_d > 64:
        q, k, v = _qknorm_rope_pack_torch_fallback(qkv, q_norm_w, k_norm_w, rope, modality_ids, num_modality, num_q, num_kv, head_dim, eps, qkv.dtype)
        if sp_size > 1 and sp_group is not None:
            return _ulysses_packed_qkv_a2a(q, k, v, sp_group, quant_scheme)
        return q, k, v

    if qkv.stride(1) != 1:
        qkv = qkv.contiguous()
    local_q = num_q // sp_size
    local_kv = num_kv // sp_size
    total_local_heads = local_q + 2 * local_kv
    send_buf = _pack_sp_heads(qkv, q_norm_w, k_norm_w, rope, modality_ids, num_modality, num_q, num_kv, head_dim, eps, sp_size)
    if sp_size > 1 and sp_group is not None:
        recv_buf = _sp_exchange(send_buf, sp_group, quant_scheme)
    else:
        recv_buf = send_buf
    del send_buf

    seq_full = sp_size * seq_local
    q_out = qkv.new_empty((seq_full, local_q, head_dim))
    k_out = qkv.new_empty((seq_full, local_kv, head_dim))
    v_out = qkv.new_empty((seq_full, local_kv, head_dim))
    # CUDA limits grid.y to 65535. A padded 1M-token sequence needs larger tiles.
    tokens_per_block = 32 if seq_full > 65535 * 16 else 16
    _unpack_qkv_kernel[(total_local_heads, triton.cdiv(seq_full, tokens_per_block))](
        recv_buf.view(seq_full, total_local_heads, head_dim),
        q_out,
        k_out,
        v_out,
        seq_full,
        local_q=local_q,
        local_kv=local_kv,
        D=head_dim,
        BT=tokens_per_block,
        num_warps=4,
    )
    return q_out, k_out, v_out


def _fused_sp_out_gate(
    out: torch.Tensor,
    gate: torch.Tensor,
    sp_group: dist.ProcessGroup | None,
    quant_scheme: str | None = None,
) -> torch.Tensor:
    seq_full, local_h, head_dim = out.shape
    sp_size = 1 if sp_group is None else dist.get_world_size(sp_group)
    seq_local = seq_full // sp_size
    if not _is_real_cuda(out) or head_dim != 128:
        if sp_size > 1 and sp_group is not None:
            out = _ulysses_out_a2a(out, sp_group, quant_scheme)
        return (out.float() * torch.sigmoid(gate.float()).unsqueeze(-1)).to(out.dtype).reshape(seq_local, sp_size * local_h * head_dim)

    if gate.stride(1) != 1:
        gate = gate.contiguous()
    if sp_size > 1 and sp_group is not None:
        send_buf = out.view(sp_size, seq_local, local_h, head_dim).contiguous()
        recv_buf = _sp_exchange(send_buf, sp_group, quant_scheme)
    else:
        recv_buf = out.view(1, seq_local, local_h, head_dim).contiguous()
    return _gate_received(recv_buf, gate)


def _gate_received(recv_buf, gate):
    sp_size, seq_local, local_h, head_dim = recv_buf.shape
    res = torch.empty((seq_local, sp_size * local_h * head_dim), dtype=recv_buf.dtype, device=recv_buf.device)
    _unpack_out_gate_kernel[(sp_size * local_h, triton.cdiv(seq_local, 16))](
        recv_buf,
        gate,
        res,
        seq_local,
        gate.stride(0),
        sp_size=sp_size,
        local_h=local_h,
        D=head_dim,
        BT=16,
        num_warps=4,
    )
    return res


@triton.jit
def _sink_scale_inplace_kernel(
    out_ptr,
    lse_ptr,
    sinks_ptr,
    used,
    s_tot,
    H: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
):
    """Apply `out[:used] *= sigmoid(lse - sink)` and zero `out[used:s_tot]` in-place without FP32 buffer allocation."""
    h = tl.program_id(0)
    t = tl.program_id(1).to(tl.int64) * BT + tl.arange(0, BT)
    tmask = t < s_tot
    d = tl.arange(0, D)
    sink = tl.load(sinks_ptr + h).to(tl.float32)
    lse_v = tl.load(lse_ptr + h.to(tl.int64) * used + t, mask=t < used, other=0.0).to(tl.float32)
    sc = tl.where(t < used, tl.sigmoid(lse_v - sink), 0.0)
    ptr = out_ptr + (t[:, None] * H + h) * D + d[None, :]
    val = tl.load(ptr, mask=tmask[:, None], other=0.0).to(tl.float32)
    tl.store(ptr, (val * sc[:, None]).to(out_ptr.dtype.element_ty), mask=tmask[:, None])


def _run_fa_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks_local: torch.Tensor | None,
    used_tokens: int,
    softmax_scale: float,
) -> torch.Tensor:
    total_tokens, num_heads, head_dim = q.shape
    used = used_tokens if 0 < used_tokens <= total_tokens else total_tokens
    if used <= 0:
        return q.new_zeros(total_tokens, num_heads, head_dim)

    if _HAS_MATE_FA and q.device.type == "musa":
        _log_attn_path_once("mate_flash_attn_varlen (MUSA)")
        out_buf = q.new_empty(total_tokens, num_heads, head_dim)
        out_raw, lse = _mate_fa_func(
            q[None, :used],
            k[None, :used],
            v[None, :used],
            max_seqlen_q=used,
            max_seqlen_k=used,
            softmax_scale=softmax_scale,
            causal=False,
            return_softmax_lse=True,
            out=out_buf[None, :used],
        )
        if out_raw.data_ptr() != out_buf.data_ptr():
            out_buf[:used].copy_(out_raw[0])
        if sinks_local is not None and (head_dim & (head_dim - 1)) == 0:
            _sink_scale_inplace_kernel[(num_heads, triton.cdiv(total_tokens, 16))](
                out_buf,
                lse[0].contiguous(),
                sinks_local.float().contiguous(),
                used,
                total_tokens,
                H=num_heads,
                D=head_dim,
                BT=16,
                num_warps=4,
            )
        elif sinks_local is not None:
            lse_t = lse[0].transpose(0, 1)
            scale = torch.sigmoid(lse_t.float() - sinks_local.float().unsqueeze(0)).unsqueeze(-1)
            out_buf[:used] = (out_buf[:used].float() * scale).to(q.dtype)
            if used < total_tokens:
                out_buf[used:].zero_()
        elif used < total_tokens:
            out_buf[used:].zero_()
        return out_buf

    if _HAS_FA3_INTERFACE and _is_real_cuda(q) and torch.cuda.get_device_capability(q.device)[0] == 9:
        out_raw, lse, *_ = _fa3_func(
            q[None, :used],
            k[None, :used],
            v[None, :used],
            softmax_scale=softmax_scale,
            causal=False,
            return_attn_probs=True,
        )
        out_raw = out_raw[0]
        if sinks_local is not None:
            # A virtual key with logit sink and zero value scales the live attention.
            lse_t = lse[0].transpose(0, 1)
            scale = torch.sigmoid(lse_t.float() - sinks_local.float().unsqueeze(0)).unsqueeze(-1)
            out_raw = (out_raw.float() * scale).to(q.dtype)
        if used < total_tokens:
            full = q.new_zeros(total_tokens, num_heads, head_dim)
            full[:used] = out_raw
            return full
        return out_raw

    # PyTorch reference fallback (CPU / non-Hopper testing)
    _log_attn_path_once("torch reference (SLOW)")
    out = q.new_zeros(total_tokens, num_heads, head_dim)
    repeat = num_heads // k.shape[1]
    if repeat > 1:
        k_seg = k[:used].unsqueeze(2).expand(used, k.shape[1], repeat, head_dim).reshape(used, num_heads, head_dim)
        v_seg = v[:used].unsqueeze(2).expand(used, v.shape[1], repeat, head_dim).reshape(used, num_heads, head_dim)
    else:
        k_seg, v_seg = k[:used], v[:used]
    # Bound the reference path's score buffer for long sequences.
    k_seg, v_seg = k_seg.float(), v_seg.float()
    query_rows = max(1, (16 * 1024 * 1024) // (num_heads * used))
    for start in range(0, used, query_rows):
        stop = min(start + query_rows, used)
        logits = torch.einsum("qhd,khd->hqk", q[start:stop].float(), k_seg) * softmax_scale
        if sinks_local is not None:
            sink_col = sinks_local.float().view(num_heads, 1, 1).expand(num_heads, stop - start, 1)
            probs = F.softmax(torch.cat([logits, sink_col], dim=-1), dim=-1)[..., :-1]
        else:
            probs = F.softmax(logits, dim=-1)
        out[start:stop] = torch.einsum("hqk,khd->qhd", probs, v_seg).to(q.dtype)
    return out


@lru_cache(maxsize=1)
def get_magi2_sage_attn2():
    from lightx2v.common.ops.attn.sage_attn import sageattn
    from lightx2v.utils.registry_factory import ATTN_WEIGHT_REGISTER

    if sageattn is None:
        raise ImportError("MAGI-2 Sage2 backends require sageattention with return_lse support.")
    return ATTN_WEIGHT_REGISTER["sage_attn2"]()


def _run_sage_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks_local: torch.Tensor | None,
    used_tokens: int,
    softmax_scale: float,
    sp_group: dist.ProcessGroup | None = None,
    *,
    use_triton: bool = False,
    load_balance: bool = True,
) -> torch.Tensor:
    total, heads, dim = q.shape
    used = used_tokens if 0 < used_tokens <= total else total
    if used == 0:
        return torch.empty_like(q)

    if use_triton:
        kernel, balancer = sage2_dispatch.get_backend(q, k, v, sinks_local, used, sp_group, load_balance)
        if kernel is not None:
            _ensure_triton_allocator(q.device)
            return kernel(q, k, v, sinks_local, used, softmax_scale, balancer)

    # Use one KV head per batch item so Sage's LSE correction for centered K
    # broadcasts across the corresponding query heads, including with SP < 8.
    groups = k.shape[1]
    heads_per_group = heads // groups

    # SageAttention 2.2 uses 32-bit batch offsets. Long sequences with small
    # SP can exceed that range, so run each independent KV group separately.
    if groups > 1 and used * heads * dim >= 2**31:
        result = torch.empty_like(q)
        for group in range(groups):
            q_heads = slice(group * heads_per_group, (group + 1) * heads_per_group)
            kv_head = slice(group, group + 1)
            sinks = None if sinks_local is None else sinks_local[..., q_heads]
            result[:, q_heads] = _run_sage_with_sinks(q[:, q_heads], k[:, kv_head], v[:, kv_head], sinks, used, softmax_scale)
        return result

    out, lse = get_magi2_sage_attn2().apply_with_lse(
        q[:used].view(used, groups, heads_per_group, dim).transpose(0, 1),
        k[:used].transpose(0, 1).unsqueeze(2),
        v[:used].transpose(0, 1).unsqueeze(2),
        softmax_scale=softmax_scale,
    )
    out = out.view(groups, used, heads_per_group, dim)
    if sinks_local is not None:
        # A sink contributes exp(sink) only to the softmax denominator.
        scale = torch.sigmoid(lse.float().view(groups, used, heads_per_group) - sinks_local.float().view(groups, 1, heads_per_group))
        out.mul_(scale.unsqueeze(-1))

    if groups == 1 and used == total:
        return out[0]
    result = torch.empty_like(q)
    result[:used].view(used, groups, heads_per_group, dim).copy_(out.transpose(0, 1))
    result[used:].zero_()
    return result


@triton.jit
def _quant_attn_seq128_fp8_kernel(x_ptr, q_ptr, s_ptr, used, H: tl.constexpr, D: tl.constexpr):
    """Per-128-token block E4M3 quantization for [used, H, D] attention Q/K tensors."""
    pid_b = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    offs_t = pid_b * 128 + tl.arange(0, 128)
    mask_t = offs_t < used
    offs_d = tl.arange(0, D)
    ptrs = x_ptr + (offs_t[:, None] * H + pid_h) * D + offs_d[None, :]
    x = tl.load(ptrs, mask=mask_t[:, None], other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x)), 1e-12)
    scale = amax / 448.0
    q = tl.clamp(x / scale, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(q_ptr + (offs_t[:, None] * H + pid_h) * D + offs_d[None, :], q, mask=mask_t[:, None])
    tl.store(s_ptr + pid_b * H + pid_h, scale)


@triton.jit
def _quant_attn_per_ch_fp8_kernel(x_ptr, s_ptr, q_ptr, used, H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr):
    """Per-channel E4M3 quantization for [used, H, D] attention V tensors using precomputed scales [H, D]."""
    pid_b = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    offs_t = pid_b * BT + tl.arange(0, BT)
    mask_t = offs_t < used
    offs_d = tl.arange(0, D)
    scale = tl.load(s_ptr + pid_h * D + offs_d).to(tl.float32)
    ptrs = x_ptr + (offs_t[:, None] * H + pid_h) * D + offs_d[None, :]
    x = tl.load(ptrs, mask=mask_t[:, None], other=0.0).to(tl.float32)
    q = tl.clamp(x / scale[None, :], -448.0, 448.0).to(tl.float8e4nv)
    tl.store(q_ptr + (offs_t[:, None] * H + pid_h) * D + offs_d[None, :], q, mask=mask_t[:, None])


def _quant_attn_seq128_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if not x.is_contiguous():
        x = x.contiguous()
    used, h, d = x.shape
    nb = (used + 127) // 128
    qx = torch.empty((used, h, d), dtype=torch.float8_e4m3fn, device=x.device)
    sx = torch.empty((nb, h, 1), dtype=torch.float32, device=x.device)
    _quant_attn_seq128_fp8_kernel[(nb, h)](x, qx, sx, used, H=h, D=d, num_warps=4)
    return qx, sx


def _quant_attn_per_ch_fp8(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if not v.is_contiguous():
        v = v.contiguous()
    used, h, d = v.shape
    sv = (v.abs().amax(dim=0).float().clamp_min(1e-12) / _FP8_E4M3_MAX).contiguous()
    qv = torch.empty((used, h, d), dtype=torch.float8_e4m3fn, device=v.device)
    bt = 64
    _quant_attn_per_ch_fp8_kernel[(triton.cdiv(used, bt), h)](v, sv, qv, used, H=h, D=d, BT=bt, num_warps=4)
    return qv, sv.view(1, h, d)


def _run_mate_fp8_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks_local: torch.Tensor | None,
    used_tokens: int,
    softmax_scale: float,
) -> torch.Tensor:
    total_tokens, num_heads, head_dim = q.shape
    used = used_tokens if 0 < used_tokens <= total_tokens else total_tokens
    if used <= 0:
        return q.new_zeros(total_tokens, num_heads, head_dim)
    if not (_HAS_MATE_SAGE_FP8 and q.device.type == "musa" and (head_dim & (head_dim - 1)) == 0):
        return _run_fa_with_sinks(q, k, v, sinks_local, used_tokens, softmax_scale)

    _log_attn_path_once("mate_sage_attn_fp8 (MUSA mubin 128x128x-1x1)")
    qf, qs = _quant_attn_seq128_fp8(q[:used])
    kf, ks = _quant_attn_seq128_fp8(k[:used])
    vf, vs = _quant_attn_per_ch_fp8(v[:used])
    out_raw, lse = _mate_sage_attn_quantized(
        qf.unsqueeze(0),
        kf.unsqueeze(0),
        vf.unsqueeze(0),
        qs.unsqueeze(0),
        ks.unsqueeze(0),
        vs.unsqueeze(0),
        softmax_scale=softmax_scale,
        causal=False,
        quant_recipe=(128, 128, -1, 1),
        return_lse=True,
        backend="mubin",
    )
    del qf, qs, kf, ks, vf, vs
    if used == total_tokens:
        out_buf = out_raw[0]
    else:
        out_buf = q.new_empty(total_tokens, num_heads, head_dim)
        out_buf[:used].copy_(out_raw[0])
        del out_raw
    if sinks_local is not None:
        _sink_scale_inplace_kernel[(num_heads, triton.cdiv(total_tokens, 16))](
            out_buf,
            lse[0].contiguous(),
            sinks_local.float().contiguous(),
            used,
            total_tokens,
            H=num_heads,
            D=head_dim,
            BT=16,
            num_warps=4,
        )
    elif used < total_tokens:
        out_buf[used:].zero_()
    return out_buf


def _pipelined_sp_attention(send, gate, sinks, used_tokens, scale, group, scheme, chunk, candidates):
    """One local KV head. Send it with the last Q slice, then overlap A2A with attention."""
    from lightx2v.common.ops.attn.flashinfer_nvfp4 import flashinfer_nvfp4_with_sinks, prepare_kv
    from lightx2v.common.ops.attn.ulysses_a2a_quant import start_exchange

    peers, tokens, heads, dim = send.shape
    nq = heads - 2
    total = peers * tokens
    used = used_tokens if 0 < used_tokens <= total else total
    if scheme:
        result = send.new_empty((tokens, peers, nq, dim)).transpose(0, 1)
        gates = gate.contiguous().view(tokens, peers, nq).transpose(0, 1)
    else:
        result = send.new_empty((peers, tokens, nq, dim))
    # Rank-major slices are strided. The codec reads/writes those views directly.
    receive = start_exchange(send[:, :, nq - chunk :], group, scheme)
    returns = []
    for start in range(nq - chunk, -1, -chunk):
        current = receive
        if start:
            receive = start_exchange(send[:, :, start - chunk : start], group, scheme)
        incoming = current().view(total, -1, dim)
        if start == nq - chunk:
            k = incoming[:, chunk : chunk + 1].contiguous()
            v = incoming[:, chunk + 1 :].contiguous()
            packed = prepare_kv(k[:used, 0], v[:used, 0], candidates)
        local_sinks = None if sinks is None else sinks[..., start : start + chunk]
        out = flashinfer_nvfp4_with_sinks(
            incoming[:, :chunk],
            k,
            v,
            local_sinks,
            used,
            scale,
            candidates=candidates,
            packed_kv=packed,
        )
        target = result[:, :, start : start + chunk]
        part_gate = gates[:, :, start : start + chunk] if scheme else None
        returns.append(start_exchange(out.view(peers, tokens, chunk, dim), group, scheme, target=target, gate=part_gate))
    for finish in returns:
        finish()
    if scheme:
        return result.transpose(0, 1).view(tokens, -1)
    return _gate_received(result, gate.contiguous())



def _run_supa_sdpa_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks_local: torch.Tensor | None,
    used_tokens: int,
    softmax_scale: float,
) -> torch.Tensor:
    """Biren BR166M native FlashAttention + exact Attention Sink LSE fusion."""
    import torch_br

    total_tokens, num_heads, head_dim = q.shape
    used = used_tokens if 0 < used_tokens <= total_tokens else total_tokens
    if used == 0:
        return torch.empty_like(q)

    num_kv = k.shape[1]
    q_h = q[:used].transpose(0, 1).contiguous()
    k_h = k[:used].transpose(0, 1)
    v_h = v[:used].transpose(0, 1)
    if num_kv != num_heads:
        g = num_heads // num_kv
        k_h = k_h.unsqueeze(1).expand(num_kv, g, used, head_dim).reshape(num_heads, used, head_dim).contiguous()
        v_h = v_h.unsqueeze(1).expand(num_kv, g, used, head_dim).reshape(num_heads, used, head_dim).contiguous()
    else:
        k_h = k_h.contiguous()
        v_h = v_h.contiguous()

    out_h, stats = torch_br.sueager_scaled_dot_product_attention_fwd(
        q_h, k_h, v_h, None, 0.0, False, float(softmax_scale)
    )
    if sinks_local is not None:
        st_bb = torch.empty(stats.shape, dtype=stats.dtype, device=stats.device)
        st_bb.copy_(stats)
        st = st_bb.float()
        if num_heads >= 2 and num_heads % 2 == 0:
            st4 = st.view(2, 2, num_heads // 2, used)
            m = st4[:, 0].reshape(num_heads, used)
            l = st4[:, 1].reshape(num_heads, used)
        else:
            m = st[:num_heads]
            l = st[num_heads:]
        lse = m + torch.log(l.clamp_min(1e-12))
        sink_scale = torch.sigmoid(lse - sinks_local.float().view(num_heads, 1))
        out_h = (out_h.float() * sink_scale.unsqueeze(-1)).to(q.dtype)

    out_bb = torch.empty((num_heads, used, head_dim), dtype=q.dtype, device=q.device)
    out_bb.copy_(out_h)
    out_used = out_bb.transpose(0, 1).contiguous()
    if used == total_tokens:
        return out_used
    result = torch.empty_like(q)
    result[:used].copy_(out_used)
    result[used:].zero_()
    return result

@torch.library.custom_op("lightx2v::magi2_sink_attn_qkv", mutates_args=())
def magi2_sink_attn_qkv_op(
    qkv: torch.Tensor,
    gate: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope: torch.Tensor,
    modality_ids: torch.Tensor,
    sinks_local: torch.Tensor,
    used_tokens: int,
    num_modality: int,
    num_q: int,
    num_kv: int,
    head_dim: int,
    eps: float,
    softmax_scale: float,
    sp_group_key: int,
    attn_type: str = "flash_attn3",
    seq_p_quant_scheme: str | None = None,
    sp_head_chunk: int = 0,
    scale_candidates: int = 127,
    sage2_load_balance: bool = True,
) -> torch.Tensor:
    sp_group = _get_process_group(sp_group_key)
    sinks_arg = sinks_local if sinks_local.numel() > 0 else None
    if sp_head_chunk and sp_group is not None and attn_type == "flashinfer_nvfp4":
        peers = dist.get_world_size(sp_group)
        if peers == num_kv and peers > 1 and num_q % (peers * sp_head_chunk) == 0 and head_dim == 128 and _is_real_cuda(qkv) and 64 <= rope.size(-1) <= 128 and rope.size(-1) % 2 == 0:
            send = _pack_sp_heads(qkv.contiguous(), q_norm_w, k_norm_w, rope, modality_ids, num_modality, num_q, num_kv, head_dim, eps, peers)
            return _pipelined_sp_attention(send, gate, sinks_arg, used_tokens, softmax_scale, sp_group, seq_p_quant_scheme, sp_head_chunk, scale_candidates)
    q, k, v = _fused_qknorm_rope_sp_prep(qkv, q_norm_w, k_norm_w, rope, modality_ids, num_modality, num_q, num_kv, head_dim, eps, sp_group, seq_p_quant_scheme)
    if attn_type == "supa_sdpa":
        out = _run_supa_sdpa_with_sinks(q, k, v, sinks_arg, used_tokens, softmax_scale)
    elif attn_type == "flash_attn3":
        out = _run_fa_with_sinks(q, k, v, sinks_arg, used_tokens, softmax_scale)
    elif attn_type in ("sage_attn2", "sage_attn2_triton"):
        out = _run_sage_with_sinks(q, k, v, sinks_arg, used_tokens, softmax_scale, sp_group, use_triton=attn_type == "sage_attn2_triton", load_balance=sage2_load_balance)
    elif attn_type == "mate_fp8":
        out = _run_mate_fp8_with_sinks(q, k, v, sinks_arg, used_tokens, softmax_scale)
    elif attn_type == "flashinfer_nvfp4":
        from lightx2v.common.ops.attn.flashinfer_nvfp4 import flashinfer_nvfp4_with_sinks

        out = flashinfer_nvfp4_with_sinks(q, k, v, sinks_arg, used_tokens, softmax_scale, candidates=scale_candidates)
    else:
        raise ValueError(f"Unsupported MAGI-2 attn_type: {attn_type!r}")
    del q, k, v
    return _fused_sp_out_gate(out, gate, sp_group, seq_p_quant_scheme)


@magi2_sink_attn_qkv_op.register_fake
def _magi2_sink_attn_qkv_fake(
    qkv: torch.Tensor,
    gate: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope: torch.Tensor,
    modality_ids: torch.Tensor,
    sinks_local: torch.Tensor,
    used_tokens: int,
    num_modality: int,
    num_q: int,
    num_kv: int,
    head_dim: int,
    eps: float,
    softmax_scale: float,
    sp_group_key: int,
    attn_type: str = "flash_attn3",
    seq_p_quant_scheme: str | None = None,
    sp_head_chunk: int = 0,
    scale_candidates: int = 127,
    sage2_load_balance: bool = True,
) -> torch.Tensor:
    return qkv.new_empty((qkv.shape[0], num_q * head_dim))


def _run_ffa_block_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_ranges: torch.Tensor,
    k_ranges: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    if _HAS_MAGI_FFA and _is_real_cuda(q) and torch.cuda.get_device_capability(q.device)[0] >= 9:
        out, _ = _magi_flex_flash_attn_func(
            q,
            k,
            v,
            q_ranges,
            k_ranges,
            softmax_scale=softmax_scale,
            deterministic=True,
            disable_fwd_atomic_reduction=True,
            auto_range_merge=True,
        )
        return out
    seq_len, num_heads, _ = q.shape
    mask = torch.zeros((seq_len, seq_len), dtype=torch.bool, device=q.device)
    for (q0, q1), (k0, k1) in zip(q_ranges.tolist(), k_ranges.tolist()):
        mask[q0:q1, k0:k1] = True
    enable_gqa = k.shape[1] != num_heads
    return (
        F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
            attn_mask=mask,
            scale=softmax_scale,
            enable_gqa=enable_gqa,
        )[0]
        .transpose(0, 1)
        .contiguous()
    )


@torch.library.custom_op("lightx2v::magi2_ffa_block_attn_qkv", mutates_args=())
def magi2_ffa_block_attn_qkv_op(
    qkv: torch.Tensor,
    gate: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope: torch.Tensor,
    modality_ids: torch.Tensor,
    q_ranges: torch.Tensor,
    k_ranges: torch.Tensor,
    num_modality: int,
    num_q: int,
    num_kv: int,
    head_dim: int,
    eps: float,
    softmax_scale: float,
    sp_group_key: int,
) -> torch.Tensor:
    sp_group = _get_process_group(sp_group_key)
    q, k, v = _fused_qknorm_rope_sp_prep(qkv, q_norm_w, k_norm_w, rope, modality_ids, num_modality, num_q, num_kv, head_dim, eps, sp_group)
    out = _run_ffa_block_attn(q, k, v, q_ranges, k_ranges, softmax_scale)
    return _fused_sp_out_gate(out, gate, sp_group)


@magi2_ffa_block_attn_qkv_op.register_fake
def _magi2_ffa_block_attn_qkv_fake(
    qkv: torch.Tensor,
    gate: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope: torch.Tensor,
    modality_ids: torch.Tensor,
    q_ranges: torch.Tensor,
    k_ranges: torch.Tensor,
    num_modality: int,
    num_q: int,
    num_kv: int,
    head_dim: int,
    eps: float,
    softmax_scale: float,
    sp_group_key: int,
) -> torch.Tensor:
    return qkv.new_empty((qkv.shape[0], num_q * head_dim))
