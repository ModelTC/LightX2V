"""Persistent Ascend NPU Triton fused RMSNorm + AdaLN modulation backend for LTX-2 DiT."""

from __future__ import annotations

import functools
import math
from typing import Optional

import torch
from torch import Tensor
from torch.utils._python_dispatch import _get_current_dispatch_mode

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

# Plain ND ACL storage formats safe for raw Triton pointer arithmetic.
_ACL_PLAIN_ND_FORMATS = frozenset({0, 2, 30})
_PLAIN_TENSORS = (Tensor, torch.nn.Parameter)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_HIDDEN_DIM = 16384
_BLOCK_C_WIDE = 2048
_SINGLE_PASS_MAX_C = 2048
_BLOCK_R_NARROW = 4

_NPU_TRITON_READY = False
_WARMED_SPECS: set[tuple[int, torch.dtype, int, bool, bool, int, bool, bool]] = set()


def _has_npu_triton_backend() -> bool:
    global _NPU_TRITON_READY
    if _NPU_TRITON_READY:
        return True
    if triton is None or torch_npu is None:
        return False
    try:
        target = triton.runtime.driver.active.get_current_target()
    except Exception:
        return False
    if target.backend == "npu":
        _NPU_TRITON_READY = True
        return True
    return False


def _npu_device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.npu.current_device()


@functools.lru_cache(maxsize=8)
def _npu_vector_core_count(device_index: int) -> int:
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(device_index)
        nvc = int(props["num_vectorcore"])
        if nvc > 0:
            return nvc
    except Exception:
        pass
    return 40


def _is_valid_eps(eps: float) -> bool:
    return isinstance(eps, (int, float)) and not isinstance(eps, bool) and math.isfinite(eps) and eps > 0.0


def _is_plain_npu_nd(tensor: Tensor) -> bool:
    return torch_npu.get_npu_format(tensor) in _ACL_PLAIN_ND_FORMATS


def _check_tensor(tensor: Tensor, *, device: torch.device, dtype: torch.dtype) -> bool:
    return (
        type(tensor) in _PLAIN_TENSORS
        and tensor.device == device
        and tensor.dtype == dtype
        and not (torch.is_grad_enabled() and tensor.requires_grad)
        and tensor.numel() > 0
        and tensor.stride(-1) == 1
        and _is_plain_npu_nd(tensor)
    )


def _storage_byte_span(tensor: Tensor) -> tuple[int, int, int]:
    """Return ``(storage_ptr, start_byte, end_byte)`` covering all addressed elements."""
    es = tensor.element_size()
    base = tensor.storage_offset()
    lo = 0
    hi = 0
    for size, stride in zip(tensor.shape, tensor.stride()):
        if size > 1:
            span = (size - 1) * stride
            if span < 0:
                lo += span
            else:
                hi += span
    return tensor.untyped_storage().data_ptr(), (base + lo) * es, (base + hi + 1) * es


def _tensors_overlap(a: Tensor, b: Tensor) -> bool:
    pa, a0, a1 = _storage_byte_span(a)
    pb, b0, b1 = _storage_byte_span(b)
    return pa == pb and a0 < b1 and b0 < a1


def _resolve_scale_shift_layout(
    x_shape: tuple[int, ...],
    scale: Tensor,
    shift: Tensor,
    *,
    strict_broadcast: bool = False,
) -> tuple[int, int, int, int, int, int, int] | None:
    """Resolve scale/shift broadcasting without materializing expanded copies.

    Returns ``(mode, b_scale, num_frames, frame_seqlen, stride_sc_row, stride_sh_row, seq_len)``
    where ``mode`` is:
      - ``0``: direct row stride (0 for global broadcast ``[1, C]``/``[C]``, or ``stride`` per token)
      - ``1``: per-batch broadcast (``s_row = row // seq_len``)
      - ``2``: 4D framewise ``[B_s, F, 1, C]``
      - ``3``: per-token broadcast across batch (``s_row = row % seq_len``)

    When ``strict_broadcast=True``, only layouts matching exact PyTorch
    ``norm(x) * (1 + scale) + shift`` semantics and preserving ``x.ndim`` are accepted.
    """
    if scale.shape != shift.shape:
        return None
    if strict_broadcast and scale.ndim > len(x_shape):
        return None

    if len(x_shape) == 2:
        m, c = x_shape
        b, seq_len = 1, m
    else:
        b, seq_len, c = x_shape
        m = b * seq_len

    if scale.ndim == 1:
        if scale.shape[0] != c:
            return None
        return (0, 1, 0, 0, 0, 0, seq_len)

    if scale.ndim == 2:
        s0, s1 = scale.shape
        if s1 != c:
            return None
        if s0 == 1:
            return (0, 1, 0, 0, 0, 0, seq_len)
        if len(x_shape) == 2:
            if s0 == m:
                return (0, 1, 0, 0, scale.stride(0), shift.stride(0), seq_len)
            return None
        # x is 3D [B, L, C]: PyTorch broadcasts 2D [L, C] as [1, L, C] along seq_len.
        if s0 == seq_len:
            if b == 1:
                return (0, 1, 0, 0, scale.stride(0), shift.stride(0), seq_len)
            return (3, 1, 0, 0, scale.stride(0), shift.stride(0), seq_len)
        return None

    if scale.ndim == 3:
        s0, s1, s2 = scale.shape
        if s2 != c or (s0 != 1 and s0 != b):
            return None
        if s1 == 1:
            if s0 == 1:
                return (0, 1, 0, 0, 0, 0, seq_len)
            return (1, b, 0, 0, scale.stride(0), shift.stride(0), seq_len)
        if s1 == seq_len:
            if s0 == 1:
                if b == 1:
                    return (0, 1, 0, 0, scale.stride(1), shift.stride(1), seq_len)
                return (3, 1, 0, 0, scale.stride(1), shift.stride(1), seq_len)
            if scale.stride(0) != seq_len * scale.stride(1) or shift.stride(0) != seq_len * shift.stride(1):
                return None
            return (0, b, 0, 0, scale.stride(1), shift.stride(1), seq_len)
        return None

    if scale.ndim == 4 and not strict_broadcast:
        s0, num_frames, s2, s3 = scale.shape
        if s2 != 1 or s3 != c or (s0 != 1 and s0 != b) or num_frames <= 0 or seq_len % num_frames != 0:
            return None
        if s0 > 1 and (scale.stride(0) != num_frames * scale.stride(1) or shift.stride(0) != num_frames * shift.stride(1)):
            return None
        return (2, s0, num_frames, seq_len // num_frames, scale.stride(1), shift.stride(1), seq_len)

    return None


def can_use_fused_rmsnorm_modulate(
    x: Tensor,
    scale: Tensor,
    shift: Tensor,
    weight: Optional[Tensor] = None,
    bias: Optional[Tensor] = None,
    eps: float = 1e-6,
    out: Optional[Tensor] = None,
    *,
    strict_broadcast: bool = False,
    round_intermediate: bool = False,
) -> bool:
    if torch.compiler.is_compiling():
        return False
    if not _is_valid_eps(eps):
        return False
    if type(x) not in _PLAIN_TENSORS or x.device.type != "npu":
        return False
    if not _has_npu_triton_backend():
        return False
    if _get_current_dispatch_mode() is not None:
        return False

    dtype = x.dtype
    if dtype not in _SUPPORTED_DTYPES:
        return False
    if x.ndim not in (2, 3) or x.numel() == 0:
        return False

    c = x.shape[-1]
    if c <= 0 or c > _MAX_HIDDEN_DIM:
        return False
    device = x.device
    if not _check_tensor(x, device=device, dtype=dtype):
        return False
    if x.ndim == 3 and x.shape[0] > 1 and x.stride(0) != x.shape[1] * x.stride(1):
        return False
    if not (_check_tensor(scale, device=device, dtype=dtype) and _check_tensor(shift, device=device, dtype=dtype)):
        return False
    layout = _resolve_scale_shift_layout(tuple(x.shape), scale, shift, strict_broadcast=strict_broadcast)
    if layout is None:
        return False

    if weight is not None:
        if not (_check_tensor(weight, device=device, dtype=dtype) and weight.shape == (c,)):
            return False
    if bias is not None:
        if not (_check_tensor(bias, device=device, dtype=dtype) and bias.shape == (c,)):
            return False
    if out is not None:
        if not (_check_tensor(out, device=device, dtype=dtype) and out.shape == x.shape):
            return False
        if out.stride(-2) < c:
            return False
        if out.ndim == 3 and out.shape[0] > 1 and out.stride(0) != out.shape[1] * out.stride(1):
            return False
        for param in (scale, shift, weight, bias):
            if param is not None and _tensors_overlap(out, param):
                return False
        if _tensors_overlap(out, x) and not (out.data_ptr() == x.data_ptr() and out.stride() == x.stride()):
            return False

    mod_mode, b_scale = layout[0], layout[1]
    dev_idx = _npu_device_index(device)
    spec_key = (
        dev_idx,
        dtype,
        c,
        weight is not None,
        bias is not None,
        mod_mode,
        mod_mode == 2 and b_scale == 1,
        round_intermediate,
    )
    if spec_key not in _WARMED_SPECS:
        with torch.npu.device(device):
            if torch.npu.is_current_stream_capturing():
                return False
    return True


if triton is not None:

    @triton.jit(
        do_not_specialize=[
            "n_rows",
            "seq_len",
            "stride_x",
            "stride_y",
            "stride_sc",
            "stride_sh",
            "num_frames",
            "frame_seqlen",
            "num_programs",
        ]
    )
    def _ltx2_rmsnorm_modulate_narrow_npu_kernel(
        x_ptr,
        y_ptr,
        sc_ptr,
        sh_ptr,
        w_ptr,
        b_ptr,
        n_rows,
        seq_len,
        stride_x,
        stride_y,
        stride_sc,
        stride_sh,
        num_frames,
        frame_seqlen,
        eps,
        num_programs,
        DIM: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_R: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        MOD_MODE: tl.constexpr,
        BROADCAST_BATCH_4D: tl.constexpr,
        ROUND_INTERMEDIATE: tl.constexpr,
    ):
        """Single-pass multi-row persistent kernel for C <= 2048 (e.g. LTX-2 audio)."""
        pid = tl.program_id(0).to(tl.int64)
        n_progs = num_programs.to(tl.int64)
        m64 = n_rows.to(tl.int64)
        seq64 = seq_len.to(tl.int64)
        nf64 = num_frames.to(tl.int64)
        fs64 = frame_seqlen.to(tl.int64)
        act_dtype = x_ptr.dtype.element_ty

        offs_r = tl.arange(0, BLOCK_R).to(tl.int64)
        offs_c = tl.arange(0, BLOCK_C)
        c_mask = offs_c < DIM

        if HAS_WEIGHT:
            w = tl.load(w_ptr + offs_c, mask=c_mask, other=1.0).to(tl.float32)
        if HAS_BIAS:
            bias = tl.load(b_ptr + offs_c, mask=c_mask, other=0.0).to(tl.float32)

        total_blocks = tl.cdiv(m64, BLOCK_R)
        blk = pid
        while blk < total_blocks:
            rows = blk * BLOCK_R + offs_r
            r_mask = rows < m64
            mask = r_mask[:, None] & c_mask[None, :]

            x = tl.load(x_ptr + rows[:, None] * stride_x + offs_c[None, :], mask=mask, other=0.0).to(tl.float32)
            x = tl.where(mask, x, 0.0)
            rstd = tl.rsqrt(tl.sum(x * x, axis=1) * (1.0 / DIM) + eps)
            x_hat = x * rstd[:, None]
            if HAS_WEIGHT:
                x_hat = x_hat * w[None, :]
            if HAS_BIAS:
                x_hat = x_hat + bias[None, :]

            if MOD_MODE == 0:
                s_rows = rows
            elif MOD_MODE == 1:
                s_rows = rows // seq64
            elif MOD_MODE == 3:
                s_rows = rows % seq64
            else:
                batch_idx = rows // seq64
                frame_idx = (rows - batch_idx * seq64) // fs64
                if BROADCAST_BATCH_4D:
                    s_rows = frame_idx
                else:
                    s_rows = batch_idx * nf64 + frame_idx

            sc = tl.load(sc_ptr + s_rows[:, None] * stride_sc + offs_c[None, :], mask=mask, other=0.0).to(tl.float32)
            sh = tl.load(sh_ptr + s_rows[:, None] * stride_sh + offs_c[None, :], mask=mask, other=0.0).to(tl.float32)
            if ROUND_INTERMEDIATE:
                x_hat = x_hat.to(act_dtype).to(tl.float32)
                one_plus_sc = (1.0 + sc).to(act_dtype).to(tl.float32)
                y = ((x_hat * one_plus_sc).to(act_dtype).to(tl.float32) + sh).to(act_dtype)
            else:
                y = (x_hat * (1.0 + sc) + sh).to(act_dtype)
            tl.store(y_ptr + rows[:, None] * stride_y + offs_c[None, :], y, mask=mask)

            blk += n_progs

    @triton.jit(
        do_not_specialize=[
            "n_rows",
            "seq_len",
            "stride_x",
            "stride_y",
            "stride_sc",
            "stride_sh",
            "num_frames",
            "frame_seqlen",
            "num_programs",
        ]
    )
    def _ltx2_rmsnorm_modulate_wide_npu_kernel(
        x_ptr,
        y_ptr,
        sc_ptr,
        sh_ptr,
        w_ptr,
        b_ptr,
        n_rows,
        seq_len,
        stride_x,
        stride_y,
        stride_sc,
        stride_sh,
        num_frames,
        frame_seqlen,
        eps,
        num_programs,
        DIM: tl.constexpr,
        BLOCK_C: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        MOD_MODE: tl.constexpr,
        BROADCAST_BATCH_4D: tl.constexpr,
        ROUND_INTERMEDIATE: tl.constexpr,
    ):
        """Two-pass UB-tiled persistent kernel for C > 2048 (e.g. LTX-2 video C=4096)."""
        pid = tl.program_id(0).to(tl.int64)
        n_progs = num_programs.to(tl.int64)
        m64 = n_rows.to(tl.int64)
        seq64 = seq_len.to(tl.int64)
        nf64 = num_frames.to(tl.int64)
        fs64 = frame_seqlen.to(tl.int64)
        act_dtype = x_ptr.dtype.element_ty
        offs_c = tl.arange(0, BLOCK_C)

        row = pid
        while row < m64:
            x_base = row * stride_x
            y_base = row * stride_y

            if MOD_MODE == 0:
                s_row = row
            elif MOD_MODE == 1:
                s_row = row // seq64
            elif MOD_MODE == 3:
                s_row = row % seq64
            else:
                batch_idx = row // seq64
                frame_idx = (row - batch_idx * seq64) // fs64
                if BROADCAST_BATCH_4D:
                    s_row = frame_idx
                else:
                    s_row = batch_idx * nf64 + frame_idx
            sc_base = s_row * stride_sc
            sh_base = s_row * stride_sh

            sum_sq = 0.0
            for c0 in tl.static_range(0, DIM, BLOCK_C):
                cols = c0 + offs_c
                m = cols < DIM
                xf = tl.load(x_ptr + x_base + cols, mask=m, other=0.0).to(tl.float32)
                xf = tl.where(m, xf, 0.0)
                sum_sq += tl.sum(xf * xf, axis=0)
            rstd = tl.rsqrt(sum_sq * (1.0 / DIM) + eps)

            for c0 in tl.static_range(0, DIM, BLOCK_C):
                cols = c0 + offs_c
                m = cols < DIM
                xf = tl.load(x_ptr + x_base + cols, mask=m, other=0.0).to(tl.float32)
                x_hat = xf * rstd
                if HAS_WEIGHT:
                    w = tl.load(w_ptr + cols, mask=m, other=1.0).to(tl.float32)
                    x_hat = x_hat * w
                if HAS_BIAS:
                    bias = tl.load(b_ptr + cols, mask=m, other=0.0).to(tl.float32)
                    x_hat = x_hat + bias

                sc = tl.load(sc_ptr + sc_base + cols, mask=m, other=0.0).to(tl.float32)
                sh = tl.load(sh_ptr + sh_base + cols, mask=m, other=0.0).to(tl.float32)
                if ROUND_INTERMEDIATE:
                    x_hat = x_hat.to(act_dtype).to(tl.float32)
                    one_plus_sc = (1.0 + sc).to(act_dtype).to(tl.float32)
                    y = ((x_hat * one_plus_sc).to(act_dtype).to(tl.float32) + sh).to(act_dtype)
                else:
                    y = (x_hat * (1.0 + sc) + sh).to(act_dtype)
                tl.store(y_ptr + y_base + cols, y, mask=m)

            row += n_progs


def fused_rmsnorm_modulate(
    x: Tensor,
    scale: Tensor,
    shift: Tensor,
    weight: Optional[Tensor] = None,
    bias: Optional[Tensor] = None,
    eps: float = 1e-6,
    out: Optional[Tensor] = None,
    *,
    strict_broadcast: bool = False,
    round_intermediate: bool = False,
) -> Tensor:
    """Fused ``(RMSNorm(x) * weight + bias) * (1 + scale) + shift`` on Ascend NPU."""
    if not can_use_fused_rmsnorm_modulate(
        x,
        scale,
        shift,
        weight=weight,
        bias=bias,
        eps=eps,
        out=out,
        strict_broadcast=strict_broadcast,
        round_intermediate=round_intermediate,
    ):
        raise ValueError("Unsupported inputs for Ascend NPU fused_rmsnorm_modulate")

    layout = _resolve_scale_shift_layout(tuple(x.shape), scale, shift, strict_broadcast=strict_broadcast)
    assert layout is not None
    mod_mode, b_scale, num_frames, frame_seqlen, stride_sc, stride_sh, seq_len = layout

    c = x.shape[-1]
    n_rows = x.numel() // c
    stride_x = x.stride(-2)
    y = torch.empty(x.shape, dtype=x.dtype, device=x.device) if out is None else out
    stride_y = y.stride(-2)

    w_arg = weight if weight is not None else x
    b_arg = bias if bias is not None else x
    dev_idx = _npu_device_index(x.device)
    num_cores = _npu_vector_core_count(dev_idx)
    broadcast_4d = mod_mode == 2 and b_scale == 1

    with torch.npu.device(x.device):
        if c <= _SINGLE_PASS_MAX_C:
            block_c = max(64, triton.next_power_of_2(c))
            total_blocks = triton.cdiv(n_rows, _BLOCK_R_NARROW)
            grid = min(num_cores, total_blocks)
            _ltx2_rmsnorm_modulate_narrow_npu_kernel[(grid,)](
                x,
                y,
                scale,
                shift,
                w_arg,
                b_arg,
                n_rows,
                seq_len,
                stride_x,
                stride_y,
                stride_sc,
                stride_sh,
                num_frames,
                frame_seqlen,
                float(eps),
                grid,
                DIM=c,
                BLOCK_C=block_c,
                BLOCK_R=_BLOCK_R_NARROW,
                HAS_WEIGHT=weight is not None,
                HAS_BIAS=bias is not None,
                MOD_MODE=mod_mode,
                BROADCAST_BATCH_4D=broadcast_4d,
                ROUND_INTERMEDIATE=round_intermediate,
            )
        else:
            grid = min(num_cores, n_rows)
            _ltx2_rmsnorm_modulate_wide_npu_kernel[(grid,)](
                x,
                y,
                scale,
                shift,
                w_arg,
                b_arg,
                n_rows,
                seq_len,
                stride_x,
                stride_y,
                stride_sc,
                stride_sh,
                num_frames,
                frame_seqlen,
                float(eps),
                grid,
                DIM=c,
                BLOCK_C=_BLOCK_C_WIDE,
                HAS_WEIGHT=weight is not None,
                HAS_BIAS=bias is not None,
                MOD_MODE=mod_mode,
                BROADCAST_BATCH_4D=broadcast_4d,
                ROUND_INTERMEDIATE=round_intermediate,
            )

    _WARMED_SPECS.add(
        (
            dev_idx,
            x.dtype,
            c,
            weight is not None,
            bias is not None,
            mod_mode,
            broadcast_4d,
            round_intermediate,
        )
    )
    return y


def try_fused_rmsnorm_modulate_with_norm(
    norm,
    x: Tensor,
    scale: Tensor,
    shift: Tensor,
) -> Optional[Tensor]:
    """Try fusing ``norm.apply(x) * (1 + scale) + shift`` via the Ascend NPU kernel.

    Returns ``None`` for TP norms, LayerNorm, mixed sensitive/infer precision,
    custom hooks, or unsupported operand shapes/layouts.
    """
    if norm is None or hasattr(norm, "bias_name") or getattr(norm, "bias", None) is not None:
        return None
    if getattr(norm, "tp_size", 1) > 1 or getattr(norm, "tp_group", None) is not None:
        return None
    if getattr(norm, "_forward_hooks", None) or getattr(norm, "_forward_pre_hooks", None):
        return None
    sens = getattr(norm, "sensitive_layer_dtype", None)
    infer = getattr(norm, "infer_dtype", None)
    if sens is not None and infer is not None and sens != infer:
        return None
    if infer is not None and infer != x.dtype:
        return None
    getter = getattr(norm, "_get_actual_weight", None)
    if callable(getter):
        weight = getter()
    else:
        if getattr(norm, "weight_diff", None) is not None:
            return None
        weight = getattr(norm, "weight", None)
    # Match NpuRmsNormWeight semantics: allow affine-free norms or NpuRmsNormWeight.
    if weight is not None and type(norm).__name__ != "NpuRmsNormWeight":
        return None
    eps = getattr(norm, "eps", 1e-6)
    if not can_use_fused_rmsnorm_modulate(
        x,
        scale,
        shift,
        weight=weight,
        eps=eps,
        strict_broadcast=True,
        round_intermediate=True,
    ):
        return None
    return fused_rmsnorm_modulate(
        x,
        scale,
        shift,
        weight=weight,
        eps=float(eps),
        strict_broadcast=True,
        round_intermediate=True,
    )


__all__ = [
    "can_use_fused_rmsnorm_modulate",
    "fused_rmsnorm_modulate",
    "try_fused_rmsnorm_modulate_with_norm",
]
