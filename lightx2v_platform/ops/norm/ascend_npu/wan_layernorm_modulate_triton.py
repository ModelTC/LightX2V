"""Persistent Ascend NPU Triton fused affine-free LayerNorm + AdaLN modulation backend for Wan DiT."""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor, nn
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
_PLAIN_TENSORS = (Tensor, nn.Parameter)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_HIDDEN_DIM = 16384

_NPU_TRITON_READY = False
_NUM_VECTORCORE_CACHE: dict[int, int] = {}
_WARMED_SPECS: set[tuple] = set()
_MAX_GRID = 65535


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


def _npu_vector_core_count(device_index: int) -> int:
    cached = _NUM_VECTORCORE_CACHE.get(device_index)
    if cached is not None:
        return cached
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(device_index)
        nvc = int(props["num_vectorcore"])
        if nvc > 0:
            _NUM_VECTORCORE_CACHE[device_index] = nvc
            return nvc
    except Exception:
        pass
    return 40


def _is_valid_eps(eps: float) -> bool:
    return isinstance(eps, (int, float)) and not isinstance(eps, bool) and math.isfinite(eps) and eps > 0.0


def _is_plain_npu_nd(tensor: Tensor) -> bool:
    return torch_npu.get_npu_format(tensor) in _ACL_PLAIN_ND_FORMATS


def _check_tensor(tensor: Tensor, *, device: torch.device) -> bool:
    return (
        type(tensor) in _PLAIN_TENSORS
        and tensor.device == device
        and tensor.dtype in _SUPPORTED_DTYPES
        and not (torch.is_grad_enabled() and tensor.requires_grad)
        and not tensor.is_neg()
        and not tensor.is_conj()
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


def _has_hooks(module) -> bool:
    return bool(getattr(module, "_forward_hooks", None) or getattr(module, "_forward_pre_hooks", None) or nn.modules.module._global_forward_hooks or nn.modules.module._global_forward_pre_hooks)


def _choose_block_c(dim: int) -> int:
    if dim >= 4096:
        return 2048
    if dim >= 1024:
        return 1024
    return max(64, triton.next_power_of_2(dim)) if triton is not None else 1024


def _resolve_wan_mod_layout(
    n_rows: int,
    dim: int,
    scale: Tensor,
    shift: Tensor,
) -> tuple[int, int, int, int, int] | None:
    """Resolve Wan scale/shift shapes without materializing broadcast copies.

    Accepts shapes matching ``x * (1 + scale.squeeze()) + shift.squeeze()`` for
    2D ``x`` of shape ``[S, D]``:
      - Global broadcast: ``[D]``, ``[1, D]``, ``[1, 1, D]`` -> ``mode=0``
      - Per-token broadcast (Wan 2.2 TI2V 5B): ``[S, D]``, ``[S, 1, D]``, ``[1, S, D]`` -> ``mode=1``
      - 4D framewise: ``[1, F, 1, D]`` with ``S % F == 0`` -> ``mode=2``

    Returns ``(mode, stride_sc, stride_sh, num_frames, frame_seqlen)`` or ``None``.
    """
    if scale.shape != shift.shape or scale.shape[-1] != dim:
        return None
    if scale.stride(-1) != 1 or shift.stride(-1) != 1:
        return None

    ndim = scale.ndim
    if ndim == 1:
        return (0, 0, 0, 0, 0)

    if ndim == 2:
        s0 = scale.shape[0]
        if s0 == 1:
            return (0, 0, 0, 0, 0)
        if s0 == n_rows:
            return (1, scale.stride(0), shift.stride(0), 0, 0)
        return None

    if ndim == 3:
        s0, s1, _ = scale.shape
        if s0 == 1 and s1 == 1:
            return (0, 0, 0, 0, 0)
        if s0 == n_rows and s1 == 1:
            return (1, scale.stride(0), shift.stride(0), 0, 0)
        if s0 == 1 and s1 == n_rows:
            return (1, scale.stride(1), shift.stride(1), 0, 0)
        return None

    if ndim == 4:
        s0, num_frames, s2, _ = scale.shape
        if s0 == 1 and s2 == 1 and num_frames > 0 and n_rows % num_frames == 0:
            if num_frames == 1:
                return (0, 0, 0, 0, 0)
            return (2, scale.stride(1), shift.stride(1), num_frames, n_rows // num_frames)
        return None

    return None


def _spec_key(
    dev_idx: int,
    x: Tensor,
    upd: Optional[Tensor],
    scale: Tensor,
    shift: Tensor,
    out_dtype: torch.dtype,
    block_c: int,
    res_mode: int,
    sensitive_fp32: bool,
    round_norm_to_infer: bool,
    mod_mode: int,
    out_align: bool,
) -> tuple:
    return (
        dev_idx,
        x.dtype,
        upd.dtype if upd is not None else None,
        scale.dtype,
        shift.dtype,
        out_dtype,
        x.shape[-1],
        block_c,
        res_mode,
        sensitive_fp32,
        round_norm_to_infer,
        mod_mode,
        (x.data_ptr() % 16) == 0,
        ((upd.data_ptr() % 16) == 0) if upd is not None else True,
        (scale.data_ptr() % 16) == 0,
        (shift.data_ptr() % 16) == 0,
        out_align,
    )


def can_use_wan_layernorm_modulate(
    x: Tensor,
    scale: Tensor,
    shift: Tensor,
    *,
    residual_update: Optional[Tensor] = None,
    eps: float = 1e-6,
    infer_dtype: Optional[torch.dtype] = None,
    sensitive_layer_dtype: Optional[torch.dtype] = None,
    out: Optional[Tensor] = None,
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
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] <= 0 or x.shape[1] > _MAX_HIDDEN_DIM:
        return False

    device = x.device
    if not _check_tensor(x, device=device):
        return False
    if not (_check_tensor(scale, device=device) and _check_tensor(shift, device=device)):
        return False

    n_rows, dim = x.shape
    layout = _resolve_wan_mod_layout(n_rows, dim, scale, shift)
    if layout is None:
        return False

    out_dtype = x.dtype if infer_dtype is None else infer_dtype
    sens_dtype = out_dtype if sensitive_layer_dtype is None else sensitive_layer_dtype
    if out_dtype not in _SUPPORTED_DTYPES or sens_dtype not in _SUPPORTED_DTYPES:
        return False
    # Mixed sensitive precision other than FP32 (e.g. FP16 sensitive with BF16 infer)
    # falls back to eager to preserve exact PyTorch promotion rules.
    if sens_dtype != out_dtype and sens_dtype != torch.float32:
        return False
    if sens_dtype == out_dtype and x.dtype != out_dtype:
        return False
    if scale.dtype != sens_dtype or shift.dtype != sens_dtype:
        return False

    res_mode = 1 if residual_update is not None else 0
    if residual_update is not None:
        if not _check_tensor(residual_update, device=device):
            return False
        if residual_update.shape != x.shape:
            return False
        if x.stride(0) < dim:
            return False
        if _tensors_overlap(x, residual_update) or _tensors_overlap(x, scale) or _tensors_overlap(x, shift):
            return False

    if out is not None:
        if not _check_tensor(out, device=device):
            return False
        if out.shape != x.shape or out.dtype != out_dtype or out.stride(0) < dim:
            return False
        if _tensors_overlap(out, scale) or _tensors_overlap(out, shift):
            return False
        if residual_update is not None and (_tensors_overlap(out, residual_update) or _tensors_overlap(out, x)):
            return False
        if residual_update is None and _tensors_overlap(out, x) and not (out.data_ptr() == x.data_ptr() and out.stride() == x.stride()):
            return False

    dev_idx = _npu_device_index(device)
    block_c = _choose_block_c(dim)
    sensitive_fp32 = sens_dtype == torch.float32
    round_norm_to_infer = sensitive_fp32 and out_dtype != torch.float32
    out_align = ((out.data_ptr() % 16) == 0) if out is not None else True
    key = _spec_key(
        dev_idx,
        x,
        residual_update,
        scale,
        shift,
        out_dtype,
        block_c,
        res_mode,
        sensitive_fp32,
        round_norm_to_infer,
        layout[0],
        out_align,
    )
    if key not in _WARMED_SPECS:
        with torch.npu.device(device):
            if torch.npu.is_current_stream_capturing():
                return False
    return True


if triton is not None:

    @triton.jit(
        do_not_specialize=[
            "n_rows",
            "stride_x",
            "stride_upd",
            "stride_out",
            "stride_sc",
            "stride_sh",
            "frame_seqlen",
            "num_programs",
        ]
    )
    def _wan_layernorm_modulate_npu_kernel(
        out_ptr,
        x_ptr,
        upd_ptr,
        sc_ptr,
        sh_ptr,
        n_rows,
        stride_x,
        stride_upd,
        stride_out,
        stride_sc,
        stride_sh,
        frame_seqlen,
        eps,
        num_programs,
        DIM: tl.constexpr,
        BLOCK_C: tl.constexpr,
        RES_MODE: tl.constexpr,
        SENSITIVE_FP32: tl.constexpr,
        ROUND_NORM_TO_INFER: tl.constexpr,
        MOD_MODE: tl.constexpr,
    ):
        """Persistent 2-pass affine-free LayerNorm + AdaLN modulation (with optional in-place residual add)."""
        zero64 = tl.full((), 0, tl.int64)
        pid = zero64 + tl.program_id(0)
        n_progs = zero64 + num_programs
        m64 = zero64 + n_rows
        sx64 = zero64 + stride_x
        su64 = zero64 + stride_upd
        so64 = zero64 + stride_out
        ssc64 = zero64 + stride_sc
        ssh64 = zero64 + stride_sh
        fs64 = zero64 + frame_seqlen

        x_dtype = x_ptr.dtype.element_ty
        out_dtype = out_ptr.dtype.element_ty
        offs_c = tl.arange(0, BLOCK_C)
        num_tiles: tl.constexpr = (DIM + BLOCK_C - 1) // BLOCK_C
        inv_dim = 1.0 / DIM

        row = pid
        while row < m64:
            x_base = row * sx64
            out_base = row * so64

            if MOD_MODE == 0:
                s_row = zero64
            elif MOD_MODE == 1:
                s_row = row
            else:
                s_row = row // fs64
            sc_base = s_row * ssc64
            sh_base = s_row * ssh64

            count = 0.0
            mean = 0.0
            m2 = 0.0
            for ti in tl.static_range(num_tiles):
                col = ti * BLOCK_C + offs_c
                tile_n = BLOCK_C if (ti + 1) * BLOCK_C <= DIM else DIM - ti * BLOCK_C
                mask = col < DIM
                if RES_MODE == 1:
                    r = tl.load(x_ptr + x_base + col, mask=mask, other=0.0).to(tl.float32)
                    u = tl.load(upd_ptr + row * su64 + col, mask=mask, other=0.0).to(tl.float32)
                    xb = (r + u).to(x_dtype)
                    tl.store(x_ptr + x_base + col, xb, mask=mask)
                    xf = xb.to(tl.float32)
                else:
                    xf = tl.load(x_ptr + x_base + col, mask=mask, other=0.0).to(tl.float32)
                t_mean = tl.sum(xf, axis=0) * (1.0 / tile_n)
                diff = xf - t_mean
                if (ti + 1) * BLOCK_C > DIM:
                    diff = tl.where(mask, diff, 0.0)
                t_m2 = tl.sum(diff * diff, axis=0)
                if ti == 0:
                    count = tile_n * 1.0
                    mean = t_mean
                    m2 = t_m2
                else:
                    new_count = count + tile_n
                    delta = t_mean - mean
                    mean = mean + delta * (tile_n / new_count)
                    m2 = m2 + t_m2 + delta * delta * (count * tile_n / new_count)
                    count = new_count

            rstd = tl.rsqrt(m2 * inv_dim + eps)

            for ti in tl.static_range(num_tiles):
                col = ti * BLOCK_C + offs_c
                mask = col < DIM
                xf = tl.load(x_ptr + x_base + col, mask=mask, other=0.0).to(tl.float32)
                sc = tl.load(sc_ptr + sc_base + col, mask=mask, other=0.0).to(tl.float32)
                sh = tl.load(sh_ptr + sh_base + col, mask=mask, other=0.0).to(tl.float32)
                yn = (xf - mean) * rstd
                if SENSITIVE_FP32:
                    if ROUND_NORM_TO_INFER:
                        yn = yn.to(out_dtype).to(tl.float32)
                    y = yn * (1.0 + sc) + sh
                else:
                    yn_b = yn.to(out_dtype).to(tl.float32)
                    one_plus_sc = (1.0 + sc).to(out_dtype).to(tl.float32)
                    y = (yn_b * one_plus_sc).to(out_dtype).to(tl.float32) + sh
                tl.store(out_ptr + out_base + col, y.to(out_dtype), mask=mask)

            row += n_progs


def wan_layernorm_modulate(
    x: Tensor,
    scale: Tensor,
    shift: Tensor,
    *,
    residual_update: Optional[Tensor] = None,
    eps: float = 1e-6,
    infer_dtype: Optional[torch.dtype] = None,
    sensitive_layer_dtype: Optional[torch.dtype] = None,
    out: Optional[Tensor] = None,
) -> Tensor:
    """Fused affine-free LayerNorm + AdaLN modulation on Ascend NPU.

    When ``residual_update`` is provided, performs ``x.add_(residual_update)``
    in-place inside pass 1 (race-free per row) and normalizes/modulates the
    updated ``x`` in pass 2, avoiding intermediate FP32/BF16 allocations.
    """
    if not can_use_wan_layernorm_modulate(
        x,
        scale,
        shift,
        residual_update=residual_update,
        eps=eps,
        infer_dtype=infer_dtype,
        sensitive_layer_dtype=sensitive_layer_dtype,
        out=out,
    ):
        raise ValueError("Unsupported inputs for Ascend NPU wan_layernorm_modulate")

    n_rows, dim = x.shape
    layout = _resolve_wan_mod_layout(n_rows, dim, scale, shift)
    assert layout is not None
    mod_mode, stride_sc, stride_sh, _num_frames, frame_seqlen = layout

    out_dtype = x.dtype if infer_dtype is None else infer_dtype
    sens_dtype = out_dtype if sensitive_layer_dtype is None else sensitive_layer_dtype
    res_mode = 1 if residual_update is not None else 0
    sensitive_fp32 = sens_dtype == torch.float32
    round_norm_to_infer = sensitive_fp32 and out_dtype != torch.float32

    y = torch.empty((n_rows, dim), dtype=out_dtype, device=x.device) if out is None else out
    upd_arg = residual_update if residual_update is not None else x
    stride_upd = residual_update.stride(0) if residual_update is not None else 0

    dev_idx = _npu_device_index(x.device)
    num_cores = _npu_vector_core_count(dev_idx)
    grid = min(num_cores, n_rows, _MAX_GRID)
    block_c = _choose_block_c(dim)

    with torch.npu.device(x.device):
        _wan_layernorm_modulate_npu_kernel[(grid,)](
            y,
            x,
            upd_arg,
            scale,
            shift,
            n_rows,
            x.stride(0),
            stride_upd,
            y.stride(0),
            stride_sc,
            stride_sh,
            frame_seqlen,
            float(eps),
            grid,
            DIM=dim,
            BLOCK_C=block_c,
            RES_MODE=res_mode,
            SENSITIVE_FP32=sensitive_fp32,
            ROUND_NORM_TO_INFER=round_norm_to_infer,
            MOD_MODE=mod_mode,
        )

    _WARMED_SPECS.add(
        _spec_key(
            dev_idx,
            x,
            residual_update,
            scale,
            shift,
            out_dtype,
            block_c,
            res_mode,
            sensitive_fp32,
            round_norm_to_infer,
            mod_mode,
            (y.data_ptr() % 16) == 0,
        )
    )
    return y


def _validate_affine_free_ln(
    norm,
    *,
    infer_dtype: torch.dtype,
    sensitive_layer_dtype: torch.dtype,
) -> Optional[float]:
    if norm is None or type(norm).__name__ != "LNWeight" or hasattr(norm, "_kernel"):
        return None
    if _has_hooks(norm):
        return None
    if getattr(norm, "tp_size", 1) > 1 or getattr(norm, "tp_group", None) is not None:
        return None
    if getattr(norm, "has_diff", False) or getattr(norm, "weight_diff", None) is not None or getattr(norm, "bias_diff", None) is not None:
        return None
    if getattr(norm, "weight_name", None) is not None or getattr(norm, "bias_name", None) is not None:
        return None
    get_w = getattr(norm, "_get_actual_weight", None)
    get_b = getattr(norm, "_get_actual_bias", None)
    weight = get_w() if callable(get_w) else getattr(norm, "weight", None)
    bias = get_b() if callable(get_b) else getattr(norm, "bias", None)
    if weight is not None or bias is not None:
        return None
    norm_infer = getattr(norm, "infer_dtype", None)
    norm_sens = getattr(norm, "sensitive_layer_dtype", None)
    if norm_infer is not None and norm_infer != infer_dtype:
        return None
    if norm_sens is not None and norm_sens != sensitive_layer_dtype:
        return None
    eps = getattr(norm, "eps", 1e-6)
    if not _is_valid_eps(eps):
        return None
    return float(eps)


def try_fused_layernorm_modulate(
    norm,
    x: Tensor,
    scale: Tensor,
    shift: Tensor,
    *,
    infer_dtype: torch.dtype,
    sensitive_layer_dtype: torch.dtype,
) -> Optional[Tensor]:
    """Try fusing affine-free ``norm.apply(x)`` + Wan AdaLN modulation on Ascend NPU."""
    eps = _validate_affine_free_ln(
        norm,
        infer_dtype=infer_dtype,
        sensitive_layer_dtype=sensitive_layer_dtype,
    )
    if eps is None:
        return None
    if not can_use_wan_layernorm_modulate(
        x,
        scale,
        shift,
        eps=eps,
        infer_dtype=infer_dtype,
        sensitive_layer_dtype=sensitive_layer_dtype,
    ):
        return None
    return wan_layernorm_modulate(
        x,
        scale,
        shift,
        eps=eps,
        infer_dtype=infer_dtype,
        sensitive_layer_dtype=sensitive_layer_dtype,
    )


def try_fused_residual_layernorm_modulate_inplace(
    norm,
    x: Tensor,
    residual_update: Tensor,
    scale: Tensor,
    shift: Tensor,
    *,
    infer_dtype: torch.dtype,
    sensitive_layer_dtype: torch.dtype,
) -> Optional[Tensor]:
    """Try fusing ``x.add_(residual_update)`` + affine-free ``norm.apply(x)`` + Wan AdaLN modulation."""
    eps = _validate_affine_free_ln(
        norm,
        infer_dtype=infer_dtype,
        sensitive_layer_dtype=sensitive_layer_dtype,
    )
    if eps is None:
        return None
    if not can_use_wan_layernorm_modulate(
        x,
        scale,
        shift,
        residual_update=residual_update,
        eps=eps,
        infer_dtype=infer_dtype,
        sensitive_layer_dtype=sensitive_layer_dtype,
    ):
        return None
    return wan_layernorm_modulate(
        x,
        scale,
        shift,
        residual_update=residual_update,
        eps=eps,
        infer_dtype=infer_dtype,
        sensitive_layer_dtype=sensitive_layer_dtype,
    )


__all__ = [
    "can_use_wan_layernorm_modulate",
    "try_fused_layernorm_modulate",
    "try_fused_residual_layernorm_modulate_inplace",
    "wan_layernorm_modulate",
]
