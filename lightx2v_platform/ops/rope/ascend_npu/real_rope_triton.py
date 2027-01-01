"""Persistent bit-exact Ascend NPU Triton kernels for ``TorchRealRope``.

Replaces the decomposed eager sequence (FP32 cast -> slice/chunk -> multiple
elementwise ops -> ``empty_like``/``cat`` -> cast back -> optional tail ``cat``)
with a single persistent-grid Triton kernel (``grid <= 65535``, pure ``int64``
token offsets, unmasked column bursts), preserving exact ``torch.equal``
semantics for both ``interleaved`` and ``split_half`` layouts.
"""

from __future__ import annotations

import importlib.util
import os

import torch

try:
    import torch_npu
except ImportError:
    torch_npu = None

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

# Plain row-major Ascend NPU formats safe for raw Triton pointer access (NCHW / ND / NCDHW).
_PLAIN_NPU_FORMATS = frozenset({0, 2, 30})
_NPU_VECTORCORE_CACHE: dict[int, int] = {}
_ASCEND_TRITON_AVAILABLE: bool | None = None
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_COMPUTE_MODE_MAP = {
    torch.float32: 0,
    torch.bfloat16: 1,
    torch.float16: 2,
}


def _broadcast_freqs(freqs: torch.Tensor, target: torch.Tensor, unsqueeze_dim: int = -2) -> torch.Tensor:
    while freqs.ndim < target.ndim:
        freqs = freqs.unsqueeze(unsqueeze_dim)
    return freqs


def _has_ascend_triton() -> bool:
    """Return True only when the installed Triton runtime provides an Ascend NPU backend."""
    global _ASCEND_TRITON_AVAILABLE
    if _ASCEND_TRITON_AVAILABLE is not None:
        return _ASCEND_TRITON_AVAILABLE
    if triton is None:
        _ASCEND_TRITON_AVAILABLE = False
        return False
    try:
        from triton.runtime import driver

        target = driver.active.get_current_target()
        if getattr(target, "backend", None) == "npu":
            _ASCEND_TRITON_AVAILABLE = True
            return True
    except (ImportError, RuntimeError, AttributeError, TypeError, ValueError):
        pass
    _ASCEND_TRITON_AVAILABLE = importlib.util.find_spec("triton.backends.ascend") is not None
    return _ASCEND_TRITON_AVAILABLE


def _env_enabled() -> bool:
    return os.getenv("LIGHTX2V_NPU_ROPE_TRITON", "1") != "0"


def _is_plain_npu_nd(*tensors: torch.Tensor) -> bool:
    if torch.compiler.is_compiling() or torch_npu is None:
        return False
    get_fmt = getattr(torch_npu, "get_npu_format", None)
    if get_fmt is None:
        return False
    for tensor in tensors:
        if tensor.layout != torch.strided or tensor.is_meta:
            return False
        if get_fmt(tensor) not in _PLAIN_NPU_FORMATS:
            return False
    return True


def _npu_num_vectorcore(device_index: int) -> int:
    cached = _NPU_VECTORCORE_CACHE.get(device_index)
    if cached is not None:
        return cached
    try:
        import triton.runtime.driver as driver

        props = driver.active.utils.get_device_properties(device_index)
        val = max(1, int(props.get("num_vectorcore", 40)))
        _NPU_VECTORCORE_CACHE[device_index] = val
        return val
    except (ImportError, RuntimeError, AttributeError, KeyError, TypeError, ValueError):
        return 40


def _pick_block_half(half: int) -> int | None:
    """Return an exact power-of-2 column tile dividing ``half`` (zero column masking)."""
    if half <= 0:
        return None
    if half % 16 == 0:
        return min(64, half & -half)
    if half in (2, 4, 8):
        return half
    return None


def _extract_cos_sin(freqs, rotary_dim: int):
    if torch.is_tensor(freqs) and torch.is_complex(freqs):
        return freqs.real, freqs.imag, True
    if isinstance(freqs, tuple) and len(freqs) == 2:
        cos, sin = freqs
        if not (torch.is_tensor(cos) and torch.is_tensor(sin)):
            return None
        return cos, sin, cos.shape[-1] == rotary_dim // 2
    if torch.is_tensor(freqs):
        if freqs.shape[-1] != rotary_dim:
            return None
        half = rotary_dim // 2
        return freqs[..., :half], freqs[..., half:], True
    return None


def _resolve_plan(
    x: torch.Tensor,
    freqs,
    layout: str,
    compute_dtype: torch.dtype,
    rotary_dim: int | None,
    unsqueeze_dim: int,
):
    if not _has_ascend_triton() or torch_npu is None or not _env_enabled() or torch.is_grad_enabled() or torch.compiler.is_compiling():
        return None
    if not (
        isinstance(x, torch.Tensor)
        and x.device.type == "npu"
        and x.ndim in (3, 4)
        and x.is_contiguous()
        and x.numel() > 0
        and x.dtype in _SUPPORTED_DTYPES
        and compute_dtype in _COMPUTE_MODE_MAP
        and layout in ("interleaved", "split_half")
    ):
        return None

    head_dim = x.shape[-1]
    rot = head_dim if (rotary_dim is None or rotary_dim == 0) else rotary_dim
    if rot <= 0 or rot > head_dim or (rot % 2 != 0):
        return None
    half = rot // 2
    block_half = _pick_block_half(half)
    if block_half is None:
        return None

    extracted = _extract_cos_sin(freqs, rot)
    if extracted is None:
        return None
    cos, sin, pairwise = extracted
    expected_width = half if pairwise else rot
    if not (
        cos.device == x.device
        and sin.device == x.device
        and cos.shape == sin.shape
        and cos.shape[-1] == expected_width
        and cos.dtype in _SUPPORTED_DTYPES
        and sin.dtype in _SUPPORTED_DTYPES
        and cos.stride(-1) == 1
        and sin.stride(-1) == 1
        and cos.numel() > 0
    ):
        return None

    target_ndim = x.ndim
    cos_b = _broadcast_freqs(cos, x, unsqueeze_dim)
    sin_b = _broadcast_freqs(sin, x, unsqueeze_dim)
    if (
        cos_b.ndim != target_ndim
        or sin_b.ndim != target_ndim
        or cos_b.shape[-1] != expected_width
        or sin_b.shape[-1] != expected_width
        or cos_b.stride(-1) != 1
        or sin_b.stride(-1) != 1
        or cos_b.shape[-2] != 1
        or sin_b.shape[-2] != 1
    ):
        return None

    if target_ndim == 3:
        seq_len, heads, _ = x.shape
        batch = 1
        if cos_b.shape[0] != seq_len or sin_b.shape[0] != seq_len:
            return None
        cos_batch_stride = 0
        sin_batch_stride = 0
        cos_row_stride = cos_b.stride(0)
        sin_row_stride = sin_b.stride(0)
    else:
        batch, seq_len, heads, _ = x.shape
        if cos_b.shape[1] != seq_len or sin_b.shape[1] != seq_len or cos_b.shape[0] not in (1, batch) or sin_b.shape[0] not in (1, batch):
            return None
        cos_batch_stride = 0 if cos_b.shape[0] == 1 else cos_b.stride(0)
        sin_batch_stride = 0 if sin_b.shape[0] == 1 else sin_b.stride(0)
        cos_row_stride = cos_b.stride(1)
        sin_row_stride = sin_b.stride(1)

    if not _is_plain_npu_nd(x, cos, sin):
        return None

    return (
        cos,
        sin,
        pairwise,
        batch,
        seq_len,
        heads,
        head_dim,
        rot,
        half,
        block_half,
        cos_batch_stride,
        sin_batch_stride,
        cos_row_stride,
        sin_row_stride,
        _COMPUTE_MODE_MAP[compute_dtype],
    )


def can_use_real_rope_npu(
    x: torch.Tensor,
    freqs,
    *,
    layout: str = "interleaved",
    compute_dtype: torch.dtype = torch.float32,
    rotary_dim: int | None = None,
    unsqueeze_dim: int = -2,
) -> bool:
    """Whether Ascend NPU Triton fast path can execute ``TorchRealRope`` bit-exactly."""
    return _resolve_plan(x, freqs, layout, compute_dtype, rotary_dim, unsqueeze_dim) is not None


if triton is not None:

    @triton.jit(
        do_not_specialize=[
            "total_tokens",
            "seq_len",
            "cos_batch_stride",
            "sin_batch_stride",
            "cos_row_stride",
            "sin_row_stride",
            "num_programs",
        ]
    )
    def _real_rope_interleaved_npu_kernel(
        out_ptr,
        x_ptr,
        cos_ptr,
        sin_ptr,
        total_tokens,
        seq_len,
        cos_batch_stride,
        sin_batch_stride,
        cos_row_stride,
        sin_row_stride,
        num_programs,
        HEADS: tl.constexpr,
        D: tl.constexpr,
        ROT: tl.constexpr,
        HALF: tl.constexpr,
        PAIRWISE: tl.constexpr,
        COMPUTE_MODE: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        BLOCK_TAIL: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        tok64 = total_tokens.to(tl.int64)
        seq64 = seq_len.to(tl.int64)
        cb_stride64 = cos_batch_stride.to(tl.int64)
        sb_stride64 = sin_batch_stride.to(tl.int64)
        cr_stride64 = cos_row_stride.to(tl.int64)
        sr_stride64 = sin_row_stride.to(tl.int64)
        np64 = num_programs.to(tl.int64)

        h_blocks = tl.cdiv(HEADS, BLOCK_H)
        total_tasks = tok64 * h_blocks
        h_offs = tl.arange(0, BLOCK_H)
        c_offs = tl.arange(0, BLOCK_HALF)
        p_offs = tl.arange(0, 2)
        if D > ROT:
            t_offs = tl.arange(0, BLOCK_TAIL)

        task = pid
        while task < total_tasks:
            t = task // h_blocks
            hb = task % h_blocks
            h_start = (hb * BLOCK_H).to(tl.int64)
            hmask = (h_start + h_offs) < HEADS
            m3 = hmask[:, None, None]

            b_idx = t // seq64
            s_idx = t % seq64
            x_base = x_ptr + t * (HEADS * D) + h_start * D
            o_base = out_ptr + t * (HEADS * D) + h_start * D
            c_row = cos_ptr + b_idx * cb_stride64 + s_idx * cr_stride64
            s_row = sin_ptr + b_idx * sb_stride64 + s_idx * sr_stride64

            for c_tile in range(0, HALF, BLOCK_HALF):
                c_idx = c_tile + c_offs
                off3 = h_offs[:, None, None] * D + c_idx[None, :, None] * 2 + p_offs[None, None, :]
                x_raw = tl.load(x_base + off3, mask=m3, other=0.0)
                if COMPUTE_MODE == 1:
                    x_pair = x_raw.to(tl.bfloat16).to(tl.float32)
                elif COMPUTE_MODE == 2:
                    x_pair = x_raw.to(tl.float16).to(tl.float32)
                else:
                    x_pair = x_raw.to(tl.float32)
                x0, x1 = tl.split(x_pair)

                if PAIRWISE:
                    c_raw = tl.load(c_row + c_idx)
                    s_raw = tl.load(s_row + c_idx)
                    if COMPUTE_MODE == 1:
                        c0 = c_raw.to(tl.bfloat16).to(tl.float32)[None, :]
                        s0 = s_raw.to(tl.bfloat16).to(tl.float32)[None, :]
                        p0a = (x0 * c0).to(tl.bfloat16).to(tl.float32)
                        p0b = (x1 * s0).to(tl.bfloat16).to(tl.float32)
                        o0 = (p0a - p0b).to(tl.bfloat16).to(out_ptr.dtype.element_ty)
                        p1a = (x0 * s0).to(tl.bfloat16).to(tl.float32)
                        p1b = (x1 * c0).to(tl.bfloat16).to(tl.float32)
                        o1 = (p1a + p1b).to(tl.bfloat16).to(out_ptr.dtype.element_ty)
                    elif COMPUTE_MODE == 2:
                        c0 = c_raw.to(tl.float16).to(tl.float32)[None, :]
                        s0 = s_raw.to(tl.float16).to(tl.float32)[None, :]
                        p0a = (x0 * c0).to(tl.float16).to(tl.float32)
                        p0b = (x1 * s0).to(tl.float16).to(tl.float32)
                        o0 = (p0a - p0b).to(tl.float16).to(out_ptr.dtype.element_ty)
                        p1a = (x0 * s0).to(tl.float16).to(tl.float32)
                        p1b = (x1 * c0).to(tl.float16).to(tl.float32)
                        o1 = (p1a + p1b).to(tl.float16).to(out_ptr.dtype.element_ty)
                    else:
                        c0 = c_raw.to(tl.float32)[None, :]
                        s0 = s_raw.to(tl.float32)[None, :]
                        o0 = (x0 * c0 - x1 * s0).to(out_ptr.dtype.element_ty)
                        o1 = (x0 * s0 + x1 * c0).to(out_ptr.dtype.element_ty)
                else:
                    cs_off2 = c_idx[:, None] * 2 + p_offs[None, :]
                    c_raw = tl.load(c_row + cs_off2)
                    s_raw = tl.load(s_row + cs_off2)
                    if COMPUTE_MODE == 1:
                        c0_v, c1_v = tl.split(c_raw.to(tl.bfloat16).to(tl.float32))
                        s0_v, s1_v = tl.split(s_raw.to(tl.bfloat16).to(tl.float32))
                        c0, c1 = c0_v[None, :], c1_v[None, :]
                        s0, s1 = s0_v[None, :], s1_v[None, :]
                        p0a = (x0 * c0).to(tl.bfloat16).to(tl.float32)
                        p0b = ((-x1) * s0).to(tl.bfloat16).to(tl.float32)
                        o0 = (p0a + p0b).to(tl.bfloat16).to(out_ptr.dtype.element_ty)
                        p1a = (x1 * c1).to(tl.bfloat16).to(tl.float32)
                        p1b = (x0 * s1).to(tl.bfloat16).to(tl.float32)
                        o1 = (p1a + p1b).to(tl.bfloat16).to(out_ptr.dtype.element_ty)
                    elif COMPUTE_MODE == 2:
                        c0_v, c1_v = tl.split(c_raw.to(tl.float16).to(tl.float32))
                        s0_v, s1_v = tl.split(s_raw.to(tl.float16).to(tl.float32))
                        c0, c1 = c0_v[None, :], c1_v[None, :]
                        s0, s1 = s0_v[None, :], s1_v[None, :]
                        p0a = (x0 * c0).to(tl.float16).to(tl.float32)
                        p0b = ((-x1) * s0).to(tl.float16).to(tl.float32)
                        o0 = (p0a + p0b).to(tl.float16).to(out_ptr.dtype.element_ty)
                        p1a = (x1 * c1).to(tl.float16).to(tl.float32)
                        p1b = (x0 * s1).to(tl.float16).to(tl.float32)
                        o1 = (p1a + p1b).to(tl.float16).to(out_ptr.dtype.element_ty)
                    else:
                        c0_v, c1_v = tl.split(c_raw.to(tl.float32))
                        s0_v, s1_v = tl.split(s_raw.to(tl.float32))
                        c0, c1 = c0_v[None, :], c1_v[None, :]
                        s0, s1 = s0_v[None, :], s1_v[None, :]
                        o0 = (x0 * c0 + (-x1) * s0).to(out_ptr.dtype.element_ty)
                        o1 = (x1 * c1 + x0 * s1).to(out_ptr.dtype.element_ty)

                out3 = tl.reshape(tl.interleave(o0, o1), (BLOCK_H, BLOCK_HALF, 2))
                tl.store(o_base + off3, out3, mask=m3)

            if D > ROT:
                for t_tile in range(ROT, D, BLOCK_TAIL):
                    t_idx = t_tile + t_offs
                    tmask = hmask[:, None] & (t_idx[None, :] < D)
                    toff = h_offs[:, None] * D + t_idx[None, :]
                    tail = tl.load(x_base + toff, mask=tmask, other=0.0)
                    tl.store(o_base + toff, tail, mask=tmask)

            task += np64

    @triton.jit(
        do_not_specialize=[
            "total_tokens",
            "seq_len",
            "cos_batch_stride",
            "sin_batch_stride",
            "cos_row_stride",
            "sin_row_stride",
            "num_programs",
        ]
    )
    def _real_rope_split_half_npu_kernel(
        out_ptr,
        x_ptr,
        cos_ptr,
        sin_ptr,
        total_tokens,
        seq_len,
        cos_batch_stride,
        sin_batch_stride,
        cos_row_stride,
        sin_row_stride,
        num_programs,
        HEADS: tl.constexpr,
        D: tl.constexpr,
        ROT: tl.constexpr,
        HALF: tl.constexpr,
        PAIRWISE: tl.constexpr,
        COMPUTE_MODE: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        BLOCK_TAIL: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        tok64 = total_tokens.to(tl.int64)
        seq64 = seq_len.to(tl.int64)
        cb_stride64 = cos_batch_stride.to(tl.int64)
        sb_stride64 = sin_batch_stride.to(tl.int64)
        cr_stride64 = cos_row_stride.to(tl.int64)
        sr_stride64 = sin_row_stride.to(tl.int64)
        np64 = num_programs.to(tl.int64)

        h_blocks = tl.cdiv(HEADS, BLOCK_H)
        total_tasks = tok64 * h_blocks
        h_offs = tl.arange(0, BLOCK_H)
        c_offs = tl.arange(0, BLOCK_HALF)
        if D > ROT:
            t_offs = tl.arange(0, BLOCK_TAIL)

        task = pid
        while task < total_tasks:
            t = task // h_blocks
            hb = task % h_blocks
            h_start = (hb * BLOCK_H).to(tl.int64)
            hmask = (h_start + h_offs) < HEADS
            m2 = hmask[:, None]

            b_idx = t // seq64
            s_idx = t % seq64
            x_base = x_ptr + t * (HEADS * D) + h_start * D
            o_base = out_ptr + t * (HEADS * D) + h_start * D
            c_row = cos_ptr + b_idx * cb_stride64 + s_idx * cr_stride64
            s_row = sin_ptr + b_idx * sb_stride64 + s_idx * sr_stride64

            for c_tile in range(0, HALF, BLOCK_HALF):
                c_idx = c_tile + c_offs
                off2 = h_offs[:, None] * D + c_idx[None, :]
                x0_raw = tl.load(x_base + off2, mask=m2, other=0.0)
                x1_raw = tl.load(x_base + HALF + off2, mask=m2, other=0.0)
                if COMPUTE_MODE == 1:
                    x0 = x0_raw.to(tl.bfloat16).to(tl.float32)
                    x1 = x1_raw.to(tl.bfloat16).to(tl.float32)
                elif COMPUTE_MODE == 2:
                    x0 = x0_raw.to(tl.float16).to(tl.float32)
                    x1 = x1_raw.to(tl.float16).to(tl.float32)
                else:
                    x0 = x0_raw.to(tl.float32)
                    x1 = x1_raw.to(tl.float32)

                if PAIRWISE:
                    c_raw = tl.load(c_row + c_idx)
                    s_raw = tl.load(s_row + c_idx)
                    if COMPUTE_MODE == 1:
                        c0 = c_raw.to(tl.bfloat16).to(tl.float32)[None, :]
                        s0 = s_raw.to(tl.bfloat16).to(tl.float32)[None, :]
                        p0a = (x0 * c0).to(tl.bfloat16).to(tl.float32)
                        p0b = (x1 * s0).to(tl.bfloat16).to(tl.float32)
                        o0 = (p0a - p0b).to(tl.bfloat16).to(out_ptr.dtype.element_ty)
                        p1a = (x0 * s0).to(tl.bfloat16).to(tl.float32)
                        p1b = (x1 * c0).to(tl.bfloat16).to(tl.float32)
                        o1 = (p1a + p1b).to(tl.bfloat16).to(out_ptr.dtype.element_ty)
                    elif COMPUTE_MODE == 2:
                        c0 = c_raw.to(tl.float16).to(tl.float32)[None, :]
                        s0 = s_raw.to(tl.float16).to(tl.float32)[None, :]
                        p0a = (x0 * c0).to(tl.float16).to(tl.float32)
                        p0b = (x1 * s0).to(tl.float16).to(tl.float32)
                        o0 = (p0a - p0b).to(tl.float16).to(out_ptr.dtype.element_ty)
                        p1a = (x0 * s0).to(tl.float16).to(tl.float32)
                        p1b = (x1 * c0).to(tl.float16).to(tl.float32)
                        o1 = (p1a + p1b).to(tl.float16).to(out_ptr.dtype.element_ty)
                    else:
                        c0 = c_raw.to(tl.float32)[None, :]
                        s0 = s_raw.to(tl.float32)[None, :]
                        o0 = (x0 * c0 - x1 * s0).to(out_ptr.dtype.element_ty)
                        o1 = (x0 * s0 + x1 * c0).to(out_ptr.dtype.element_ty)
                else:
                    c0_raw = tl.load(c_row + c_idx)
                    c1_raw = tl.load(c_row + HALF + c_idx)
                    s0_raw = tl.load(s_row + c_idx)
                    s1_raw = tl.load(s_row + HALF + c_idx)
                    if COMPUTE_MODE == 1:
                        c0 = c0_raw.to(tl.bfloat16).to(tl.float32)[None, :]
                        c1 = c1_raw.to(tl.bfloat16).to(tl.float32)[None, :]
                        s0 = s0_raw.to(tl.bfloat16).to(tl.float32)[None, :]
                        s1 = s1_raw.to(tl.bfloat16).to(tl.float32)[None, :]
                        p0a = (x0 * c0).to(tl.bfloat16).to(tl.float32)
                        p0b = ((-x1) * s0).to(tl.bfloat16).to(tl.float32)
                        o0 = (p0a + p0b).to(tl.bfloat16).to(out_ptr.dtype.element_ty)
                        p1a = (x1 * c1).to(tl.bfloat16).to(tl.float32)
                        p1b = (x0 * s1).to(tl.bfloat16).to(tl.float32)
                        o1 = (p1a + p1b).to(tl.bfloat16).to(out_ptr.dtype.element_ty)
                    elif COMPUTE_MODE == 2:
                        c0 = c0_raw.to(tl.float16).to(tl.float32)[None, :]
                        c1 = c1_raw.to(tl.float16).to(tl.float32)[None, :]
                        s0 = s0_raw.to(tl.float16).to(tl.float32)[None, :]
                        s1 = s1_raw.to(tl.float16).to(tl.float32)[None, :]
                        p0a = (x0 * c0).to(tl.float16).to(tl.float32)
                        p0b = ((-x1) * s0).to(tl.float16).to(tl.float32)
                        o0 = (p0a + p0b).to(tl.float16).to(out_ptr.dtype.element_ty)
                        p1a = (x1 * c1).to(tl.float16).to(tl.float32)
                        p1b = (x0 * s1).to(tl.float16).to(tl.float32)
                        o1 = (p1a + p1b).to(tl.float16).to(out_ptr.dtype.element_ty)
                    else:
                        c0 = c0_raw.to(tl.float32)[None, :]
                        c1 = c1_raw.to(tl.float32)[None, :]
                        s0 = s0_raw.to(tl.float32)[None, :]
                        s1 = s1_raw.to(tl.float32)[None, :]
                        o0 = (x0 * c0 + (-x1) * s0).to(out_ptr.dtype.element_ty)
                        o1 = (x1 * c1 + x0 * s1).to(out_ptr.dtype.element_ty)

                tl.store(o_base + off2, o0, mask=m2)
                tl.store(o_base + HALF + off2, o1, mask=m2)

            if D > ROT:
                for t_tile in range(ROT, D, BLOCK_TAIL):
                    t_idx = t_tile + t_offs
                    tmask = hmask[:, None] & (t_idx[None, :] < D)
                    toff = h_offs[:, None] * D + t_idx[None, :]
                    tail = tl.load(x_base + toff, mask=tmask, other=0.0)
                    tl.store(o_base + toff, tail, mask=tmask)

            task += np64


def apply_real_rope_npu(
    x: torch.Tensor,
    freqs,
    *,
    layout: str = "interleaved",
    compute_dtype: torch.dtype = torch.float32,
    rotary_dim: int | None = None,
    unsqueeze_dim: int = -2,
) -> torch.Tensor | None:
    """Apply bit-exact real RoPE on Ascend NPU, returning ``None`` on unsupported inputs."""
    plan = _resolve_plan(x, freqs, layout, compute_dtype, rotary_dim, unsqueeze_dim)
    if plan is None:
        return None
    (
        cos,
        sin,
        pairwise,
        batch,
        seq_len,
        heads,
        head_dim,
        rot,
        half,
        block_half,
        cos_batch_stride,
        sin_batch_stride,
        cos_row_stride,
        sin_row_stride,
        compute_mode,
    ) = plan

    out = torch.empty_like(x)
    total_tokens = batch * seq_len
    block_h = max(1, min(16, 1024 // block_half, triton.next_power_of_2(heads)))
    tail = head_dim - rot
    block_tail = min(64, triton.next_power_of_2(max(tail, 1)))
    h_blocks = triton.cdiv(heads, block_h)
    dev_idx = x.device.index if x.device.index is not None else torch.npu.current_device()
    num_programs = min(_npu_num_vectorcore(dev_idx) * 4, total_tokens * h_blocks, 65535)
    kernel = _real_rope_interleaved_npu_kernel if layout == "interleaved" else _real_rope_split_half_npu_kernel

    with torch.npu.device(dev_idx):
        kernel[(num_programs,)](
            out,
            x,
            cos,
            sin,
            total_tokens,
            seq_len,
            cos_batch_stride,
            sin_batch_stride,
            cos_row_stride,
            sin_row_stride,
            num_programs,
            HEADS=heads,
            D=head_dim,
            ROT=rot,
            HALF=half,
            PAIRWISE=pairwise,
            COMPUTE_MODE=compute_mode,
            BLOCK_H=block_h,
            BLOCK_HALF=block_half,
            BLOCK_TAIL=block_tail,
        )
    return out
