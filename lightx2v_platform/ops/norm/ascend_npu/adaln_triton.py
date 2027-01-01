"""Persistent 2-pass Ascend NPU Triton fused AdaLN backend for wide hidden widths."""

from __future__ import annotations

import functools

import torch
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
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_SUPPORTED_INDEX_DTYPES = (torch.int32, torch.int64)
_BLOCK_C = 2048


def _is_plain_npu_nd(tensor: torch.Tensor) -> bool:
    if torch_npu is None:
        return False
    return torch_npu.get_npu_format(tensor) in _ACL_PLAIN_ND_FORMATS


@functools.lru_cache(maxsize=1)
def _has_npu_triton_backend() -> bool:
    if triton is None:
        return False
    try:
        target = triton.runtime.driver.active.get_current_target()
    except Exception:
        return False
    return getattr(target, "backend", None) == "npu"


@functools.lru_cache(maxsize=8)
def _npu_vector_core_count(device_index: int) -> int:
    props = torch.npu.get_device_properties(device_index)
    cube = getattr(props, "cube_core_num", 0)
    if cube and cube > 0:
        return int(cube) * 2
    return 40


def _extract_norm_weight_and_eps(norm) -> tuple[torch.Tensor | None, float | None]:
    if norm is None or getattr(norm, "bias", None) is not None:
        return None, None
    # Skip mixed-precision sensitive norm layers so they preserve their exact cast path.
    sens = getattr(norm, "sensitive_layer_dtype", None)
    infer = getattr(norm, "infer_dtype", None)
    if sens is not None and infer is not None and sens != infer:
        return None, None
    getter = getattr(norm, "_get_actual_weight", None)
    if callable(getter):
        weight = getter()
    else:
        weight = getattr(norm, "weight", None)
    eps = getattr(norm, "eps", None)
    if not isinstance(eps, (int, float)):
        return None, None
    return weight, float(eps)


if triton is not None:

    @triton.jit
    def _fused_adaln_npu_kernel(
        x_ptr,
        w_ptr,
        scale_ptr,
        shift_ptr,
        idx_ptr,
        branch_ptr,
        gate_ptr,
        res_ptr,
        out_ptr,
        rows,
        WIDTH: tl.constexpr,
        SCALE_STRIDE: tl.constexpr,
        SHIFT_STRIDE: tl.constexpr,
        GATE_STRIDE: tl.constexpr,
        EPS: tl.constexpr,
        HAS_BRANCH: tl.constexpr,
        BLOCK_C: tl.constexpr,
        num_programs,
    ):
        """Two-pass persistent row-tiled AdaLN kernel fitting within Ascend UB.

        Pass 1 optionally computes the gated residual ``x + gate[idx] * branch``
        (with per-op dtype rounding matching eager ``indexed_affine(..., modulate=False)``)
        and accumulates the FP32 sum of squares across ``BLOCK_C`` column chunks.
        Pass 2 applies RMSNorm and AdaLN modulation ``(normed * (1 + scale) + shift)``.
        """
        pid = tl.program_id(0).to(tl.int64)
        act_dtype = x_ptr.dtype.element_ty

        row = pid
        while row < rows:
            t_idx = tl.load(idx_ptr + row).to(tl.int64)
            row_base = row * WIDTH
            scale_base = t_idx * SCALE_STRIDE
            shift_base = t_idx * SHIFT_STRIDE
            gate_base = t_idx * GATE_STRIDE

            sum_sq = 0.0
            for c0 in tl.static_range(0, WIDTH, BLOCK_C):
                cols = c0 + tl.arange(0, BLOCK_C)
                m = cols < WIDTH
                d = tl.load(x_ptr + row_base + cols, mask=m, other=0.0).to(tl.float32)
                if HAS_BRANCH:
                    u = tl.load(branch_ptr + row_base + cols, mask=m, other=0.0).to(tl.float32)
                    gv = tl.load(gate_ptr + gate_base + cols, mask=m, other=0.0).to(tl.float32)
                    prod = (u * gv).to(act_dtype).to(tl.float32)
                    d_res = (d + prod).to(act_dtype)
                    tl.store(res_ptr + row_base + cols, d_res, mask=m)
                    d = d_res.to(tl.float32)
                sum_sq += tl.sum(d * d, axis=0)

            inv_rms = tl.rsqrt(sum_sq / WIDTH + EPS)

            src_ptr = res_ptr if HAS_BRANCH else x_ptr
            for c0 in tl.static_range(0, WIDTH, BLOCK_C):
                cols = c0 + tl.arange(0, BLOCK_C)
                m = cols < WIDTH
                d = tl.load(src_ptr + row_base + cols, mask=m, other=0.0).to(tl.float32)
                w = tl.load(w_ptr + cols, mask=m, other=0.0).to(tl.float32)
                sc = tl.load(scale_ptr + scale_base + cols, mask=m, other=0.0).to(tl.float32)
                sh = tl.load(shift_ptr + shift_base + cols, mask=m, other=0.0).to(tl.float32)
                normed = (d * inv_rms * w).to(act_dtype).to(tl.float32)
                one_plus_sc = (1.0 + sc).to(act_dtype).to(tl.float32)
                y = ((normed * one_plus_sc).to(act_dtype).to(tl.float32) + sh).to(act_dtype)
                tl.store(out_ptr + row_base + cols, y, mask=m)

            row += num_programs


def can_use_fused_adaln_npu(
    norm,
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    branch: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
) -> bool:
    if triton is None or torch_npu is None or torch.compiler.is_compiling():
        return False
    if not _has_npu_triton_backend():
        return False
    if _get_current_dispatch_mode() is not None:
        return False

    weight, eps = _extract_norm_weight_and_eps(norm)
    if weight is None or eps is None:
        return False

    has_branch = branch is not None
    if has_branch and gate is None:
        return False

    tensors = [x, weight, shift, scale, indices]
    if has_branch:
        tensors.extend((branch, gate))
    if any(type(t) is not torch.Tensor for t in tensors):
        return False
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        return False

    dev = x.device
    if dev.type != "npu" or any(t.device != dev for t in tensors):
        return False
    if x.dtype not in _SUPPORTED_DTYPES:
        return False
    if weight.dtype != x.dtype or shift.dtype != x.dtype or scale.dtype != x.dtype:
        return False
    if indices.dtype not in _SUPPORTED_INDEX_DTYPES:
        return False

    if x.ndim != 2 or not x.is_contiguous():
        return False
    rows, width = x.shape
    if rows <= 0 or width <= 0:
        return False
    if weight.ndim != 1 or weight.shape[0] != width or not weight.is_contiguous():
        return False
    if indices.ndim != 1 or indices.shape[0] != rows or not indices.is_contiguous():
        return False
    if shift.ndim != 2 or scale.ndim != 2 or shift.shape != scale.shape or shift.shape[0] <= 0 or shift.shape[1] != width or shift.stride(-1) != 1 or scale.stride(-1) != 1:
        return False

    if has_branch:
        if branch.dtype != x.dtype or gate.dtype != x.dtype or branch.shape != x.shape or not branch.is_contiguous() or gate.ndim != 2 or gate.shape != shift.shape or gate.stride(-1) != 1:
            return False

    if any(not _is_plain_npu_nd(t) for t in tensors):
        return False
    return True


def _launch_fused_adaln_npu(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    branch: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, width = x.shape
    out = torch.empty_like(x)
    has_branch = branch is not None
    residual = torch.empty_like(x) if has_branch else x

    num_cores = _npu_vector_core_count(x.device.index or 0)
    grid = min(num_cores, rows)
    block_c = min(_BLOCK_C, triton.next_power_of_2(width))
    if block_c < 64:
        block_c = 64

    with torch.npu.device(x.device):
        _fused_adaln_npu_kernel[(grid,)](
            x,
            weight,
            scale,
            shift,
            indices,
            branch if has_branch else x,
            gate if has_branch else scale,
            residual,
            out,
            rows,
            WIDTH=width,
            SCALE_STRIDE=scale.stride(0),
            SHIFT_STRIDE=shift.stride(0),
            GATE_STRIDE=gate.stride(0) if has_branch else scale.stride(0),
            EPS=eps,
            HAS_BRANCH=has_branch,
            BLOCK_C=block_c,
            num_programs=grid,
        )
    return (residual if has_branch else x), out


def fused_adaln(
    norm,
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    branch: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not can_use_fused_adaln_npu(norm, x, shift, scale, indices, branch=branch, gate=gate):
        raise ValueError("Unsupported inputs for Ascend NPU fused_adaln")
    weight, eps = _extract_norm_weight_and_eps(norm)
    return _launch_fused_adaln_npu(x, weight, eps, shift, scale, indices, branch=branch, gate=gate)


def try_fused_adaln(
    norm,
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    branch: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not can_use_fused_adaln_npu(norm, x, shift, scale, indices, branch=branch, gate=gate):
        return None
    weight, eps = _extract_norm_weight_and_eps(norm)
    return _launch_fused_adaln_npu(x, weight, eps, shift, scale, indices, branch=branch, gate=gate)


__all__ = [
    "can_use_fused_adaln_npu",
    "fused_adaln",
    "try_fused_adaln",
]
