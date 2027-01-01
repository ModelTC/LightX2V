"""Persistent row-tiled bit-exact Ascend NPU Triton kernel for fused residual add.

Replaces the flat 1D ``Gate + offsets % WIDTH`` Triton kernel in
``qwen_image_21/infer/triton_ops.py`` on Ascend NPU, where modulo-indexed gate gathers
scalarize global memory loads and non-persistent 1D grids exceed the 65,535 grid limit
at high resolutions. Uses persistent grids (``grid <= 65535``), pure ``int64`` indexing,
and exact-divisor contiguous column tiles while matching PyTorch eager bit-for-bit
(``torch.equal``), including FP16 clamping to ``[-65504, 65504]`` with NaN preservation.
"""

from __future__ import annotations

import importlib.util
import os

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

# Plain row-major Ascend NPU formats safe for raw Triton pointer access (NCHW / ND / NCDHW).
_PLAIN_NPU_FORMATS = frozenset({0, 2, 30})
_MAX_GRID_DIM = 65535
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_NPU_VECTORCORE_CACHE: dict[int, int] = {}
_NPU_IS_950_CACHE: dict[int, bool] = {}
_ASCEND_TRITON_AVAILABLE: bool | None = None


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
        backend = getattr(target, "backend", None)
        if backend:
            _ASCEND_TRITON_AVAILABLE = backend == "npu"
            return _ASCEND_TRITON_AVAILABLE
    except (ImportError, RuntimeError, AttributeError, TypeError, ValueError):
        pass
    try:
        _ASCEND_TRITON_AVAILABLE = importlib.util.find_spec("triton.backends.ascend") is not None
    except (ImportError, ValueError, AttributeError):
        _ASCEND_TRITON_AVAILABLE = False
    return _ASCEND_TRITON_AVAILABLE


def _env_enabled() -> bool:
    return os.getenv("LIGHTX2V_NPU_RESIDUAL_ADD_TRITON", "1") != "0"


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
        from triton.runtime import driver

        props = driver.active.utils.get_device_properties(device_index)
        val = max(1, int(props.get("num_vectorcore", 40)))
        _NPU_VECTORCORE_CACHE[device_index] = val
        return val
    except (ImportError, RuntimeError, AttributeError, KeyError, TypeError, ValueError):
        return 40


def _is_ascend_950(device_index: int) -> bool:
    cached = _NPU_IS_950_CACHE.get(device_index)
    if cached is not None:
        return cached
    try:
        name = torch.npu.get_device_name(device_index)
    except (RuntimeError, AttributeError, TypeError, ValueError):
        name = ""
    is_950 = "950" in name
    _NPU_IS_950_CACHE[device_index] = is_950
    return is_950


def _pick_block_d(width: int, max_d: int) -> int | None:
    if width <= 0:
        return None
    block_d = min(max_d, width & -width)
    if block_d < 16:
        return None
    return block_d


def _resolve_plan(x: torch.Tensor, update: torch.Tensor, gate: torch.Tensor):
    if not _has_ascend_triton() or torch_npu is None or not _env_enabled() or torch.compiler.is_compiling() or _get_current_dispatch_mode() is not None:
        return None
    if not (type(x) is torch.Tensor and type(update) is torch.Tensor and type(gate) is torch.Tensor):
        return None
    if torch.is_grad_enabled() and (x.requires_grad or update.requires_grad or gate.requires_grad):
        return None
    if not (
        x.device.type == "npu"
        and x.device == update.device == gate.device
        and x.dtype in _SUPPORTED_DTYPES
        and x.dtype == update.dtype == gate.dtype
        and x.dim() >= 2
        and update.shape == x.shape
        and x.is_contiguous()
        and update.is_contiguous()
        and gate.dim() >= 1
        and gate.dim() <= x.dim()
        and gate.shape[-1] == x.shape[-1]
        and all(size == 1 for size in gate.shape[:-1])
        and gate.stride(-1) == 1
    ):
        return None
    if not _is_plain_npu_nd(x, update, gate):
        return None

    width = x.shape[-1]
    if x.numel() == 0:
        return (0, width, 0, 0)

    max_d, elem_budget = (1024, 2048) if x.dtype == torch.float32 else (2048, 4096)
    block_d = _pick_block_d(width, max_d=max_d)
    if block_d is None:
        return None

    dev_idx = x.device.index or 0
    block_m = max(1, min(8, elem_budget // block_d))
    if _is_ascend_950(dev_idx) and block_m == 2:
        block_m = 1

    num_rows = x.numel() // width
    return (num_rows, width, block_m, block_d)


if triton is not None and tl is not None:

    @triton.jit(do_not_specialize=["num_rows", "num_programs"])
    def _npu_residual_add_kernel(
        x_ptr,
        upd_ptr,
        gate_ptr,
        out_ptr,
        num_rows,
        num_programs,
        WIDTH: tl.constexpr,
        CLAMP: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        nr64 = num_rows.to(tl.int64)
        np64 = num_programs.to(tl.int64)
        dtype = x_ptr.dtype.element_ty

        m_blocks = tl.cdiv(nr64, BLOCK_M)
        m_offs = tl.arange(0, BLOCK_M).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)

        mb = pid
        while mb < m_blocks:
            r_idx = mb * BLOCK_M + m_offs
            rmask = r_idx < nr64
            m2 = rmask[:, None]

            for d_tile in range(0, WIDTH, BLOCK_D):
                d_idx = d_tile + d_offs
                off = r_idx[:, None] * WIDTH + d_idx[None, :]
                xv = tl.load(x_ptr + off, mask=m2, other=0.0).to(tl.float32)
                uv = tl.load(upd_ptr + off, mask=m2, other=0.0).to(tl.float32)
                gv = tl.load(gate_ptr + d_idx).to(tl.float32)[None, :]
                prod = (uv * gv).to(dtype).to(tl.float32)
                res = (xv + prod).to(dtype)
                if CLAMP:
                    # Comparisons preserve NaNs, matching torch.clamp(-65504, 65504).
                    rf = res.to(tl.float32)
                    rf = tl.where(rf > 65504.0, 65504.0, rf)
                    rf = tl.where(rf < -65504.0, -65504.0, rf)
                    res = rf.to(dtype)
                tl.store(out_ptr + off, res, mask=m2)

            mb += np64


def can_use_fused_residual_add_npu(x: torch.Tensor, update: torch.Tensor, gate: torch.Tensor) -> bool:
    """Return True if the persistent Ascend NPU residual-add kernel supports these tensors."""
    return _resolve_plan(x, update, gate) is not None


def fused_residual_add(x: torch.Tensor, update: torch.Tensor, gate: torch.Tensor) -> torch.Tensor | None:
    """Compute ``x + gate * update`` (with FP16 clamp) on Ascend NPU, or return ``None``."""
    plan = _resolve_plan(x, update, gate)
    if plan is None:
        return None
    num_rows, width, block_m, block_d = plan
    out = torch.empty_like(x)
    if num_rows == 0:
        return out
    dev_idx = x.device.index or 0
    num_programs = min(_npu_num_vectorcore(dev_idx) * 4, triton.cdiv(num_rows, block_m), _MAX_GRID_DIM)
    with torch.npu.device(x.device):
        _npu_residual_add_kernel[(num_programs,)](
            x,
            update,
            gate,
            out,
            num_rows,
            num_programs,
            WIDTH=width,
            CLAMP=x.dtype == torch.float16,
            BLOCK_M=block_m,
            BLOCK_D=block_d,
            enable_fp_fusion=False,
        )
    return out


__all__ = [
    "can_use_fused_residual_add_npu",
    "fused_residual_add",
]
