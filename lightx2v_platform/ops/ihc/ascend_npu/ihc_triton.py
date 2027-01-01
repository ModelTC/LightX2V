"""Persistent 2D row-tiled Ascend NPU Triton kernels for two-stream HY4 iHC."""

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
_SUPPORTED_ACT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_BLOCK_M = 8
_BLOCK_D = 1024


def _is_plain_npu_nd(tensor: torch.Tensor) -> bool:
    if torch_npu is None:
        return False
    return torch_npu.get_npu_format(tensor) in _ACL_PLAIN_ND_FORMATS


@functools.lru_cache(maxsize=8)
def _npu_vector_core_count(device_index: int) -> int:
    props = torch.npu.get_device_properties(device_index)
    cube = getattr(props, "cube_core_num", 0)
    if cube and cube > 0:
        return int(cube) * 2
    return 40


if triton is not None:

    @triton.jit
    def _ihc_read_mix_npu_kernel(
        flat_ptr,
        pre_ptr,
        out_ptr,
        tokens,
        width,
        pre_stride_row,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        num_programs,
    ):
        """Persistent 2D row-tiled two-stream iHC read mixer (bit-exact with eager)."""
        pid = tl.program_id(0).to(tl.int64)
        m_blocks = tl.cdiv(tokens, BLOCK_M)
        d_blocks = tl.cdiv(width, BLOCK_D)
        total_tasks = m_blocks * d_blocks

        m_offs = tl.arange(0, BLOCK_M)
        d_offs = tl.arange(0, BLOCK_D)
        out_dtype = out_ptr.dtype.element_ty

        task = pid
        while task < total_tasks:
            db = task % d_blocks
            mb = task // d_blocks
            rows = mb * BLOCK_M + m_offs
            cols = db * BLOCK_D + d_offs
            rm = rows < tokens
            cm = cols < width
            mask = rm[:, None] & cm[None, :]
            r64 = rows[:, None].to(tl.int64)
            p_base = rows.to(tl.int64) * pre_stride_row

            p0 = tl.load(pre_ptr + p_base, mask=rm, other=0.0).to(tl.float32)[:, None]
            p1 = tl.load(pre_ptr + p_base + 1, mask=rm, other=0.0).to(tl.float32)[:, None]

            row_base = r64 * (2 * width) + cols[None, :]
            s0 = tl.load(flat_ptr + row_base, mask=mask, other=0.0).to(tl.float32)
            s1 = tl.load(flat_ptr + row_base + width, mask=mask, other=0.0).to(tl.float32)

            tl.store(out_ptr + r64 * width + cols[None, :], (p0 * s0 + p1 * s1).to(out_dtype), mask=mask)
            task += num_programs

    @triton.jit
    def _ihc_write_npu_kernel(
        states_ptr,
        update_ptr,
        post_ptr,
        out_ptr,
        tokens,
        width,
        stride_row,
        stride_stream,
        post_stride_row,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        num_programs,
    ):
        """Persistent 2D row-tiled two-stream iHC write (eliminates 1D ``% width`` scalarization and 65535 grid overflow)."""
        pid = tl.program_id(0).to(tl.int64)
        m_blocks = tl.cdiv(tokens, BLOCK_M)
        d_blocks = tl.cdiv(width, BLOCK_D)
        total_tasks = m_blocks * d_blocks

        m_offs = tl.arange(0, BLOCK_M)
        d_offs = tl.arange(0, BLOCK_D)
        out_dtype = out_ptr.dtype.element_ty

        task = pid
        while task < total_tasks:
            db = task % d_blocks
            mb = task // d_blocks
            rows = mb * BLOCK_M + m_offs
            cols = db * BLOCK_D + d_offs
            rm = rows < tokens
            cm = cols < width
            mask = rm[:, None] & cm[None, :]
            r64 = rows[:, None].to(tl.int64)
            p_base = rows.to(tl.int64) * post_stride_row

            u = tl.load(update_ptr + r64 * width + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            p0 = tl.load(post_ptr + p_base, mask=rm, other=0.0).to(tl.float32)[:, None]
            p1 = tl.load(post_ptr + p_base + 1, mask=rm, other=0.0).to(tl.float32)[:, None]

            x0 = tl.load(states_ptr + r64 * stride_row + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            x1 = tl.load(
                states_ptr + r64 * stride_row + stride_stream + cols[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)

            out_base = r64 * (2 * width) + cols[None, :]
            tl.store(out_ptr + out_base, (x0 + p0 * u).to(out_dtype), mask=mask)
            tl.store(out_ptr + out_base + width, (x1 + p1 * u).to(out_dtype), mask=mask)
            task += num_programs


def can_use_ihc_read_mix_npu(flat: torch.Tensor, pre: torch.Tensor, out_dtype: torch.dtype) -> bool:
    if triton is None or torch_npu is None or torch.compiler.is_compiling():
        return False
    if _get_current_dispatch_mode() is not None:
        return False
    if type(flat) is not torch.Tensor or type(pre) is not torch.Tensor:
        return False
    if torch.is_grad_enabled() and (flat.requires_grad or pre.requires_grad):
        return False
    if flat.device.type != "npu" or pre.device != flat.device:
        return False
    if flat.dtype != torch.float32 or pre.dtype not in _SUPPORTED_ACT_DTYPES or out_dtype not in _SUPPORTED_ACT_DTYPES:
        return False
    if flat.ndim != 2 or pre.ndim != 2:
        return False
    n, two_d = flat.shape
    if two_d <= 0 or two_d % 2 != 0 or pre.shape != (n, 2):
        return False
    if not flat.is_contiguous() or pre.stride(-1) != 1:
        return False
    if not _is_plain_npu_nd(flat) or not _is_plain_npu_nd(pre):
        return False
    return True


def _launch_ihc_read_mix_npu(flat: torch.Tensor, pre: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    n, two_d = flat.shape
    width = two_d // 2
    out = torch.empty((n, width), device=flat.device, dtype=out_dtype)
    if n == 0:
        return out
    block_d = min(_BLOCK_D, triton.next_power_of_2(width))
    if block_d < 64:
        block_d = 64
    num_cores = _npu_vector_core_count(flat.device.index or 0)
    total_tasks = triton.cdiv(n, _BLOCK_M) * triton.cdiv(width, block_d)
    grid = min(num_cores, total_tasks)
    with torch.npu.device(flat.device):
        _ihc_read_mix_npu_kernel[(grid,)](
            flat,
            pre,
            out,
            n,
            width,
            pre.stride(0),
            BLOCK_M=_BLOCK_M,
            BLOCK_D=block_d,
            num_programs=grid,
            enable_fp_fusion=False,
        )
    return out


def try_ihc_read_mix(flat: torch.Tensor, pre: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor | None:
    if not can_use_ihc_read_mix_npu(flat, pre, out_dtype):
        return None
    return _launch_ihc_read_mix_npu(flat, pre, out_dtype)


def ihc_read_mix_npu(flat: torch.Tensor, pre: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    if not can_use_ihc_read_mix_npu(flat, pre, out_dtype):
        raise ValueError("Unsupported inputs for Ascend NPU iHC read mixer")
    return _launch_ihc_read_mix_npu(flat, pre, out_dtype)


def can_use_ihc_write_npu(states: torch.Tensor, update: torch.Tensor, post: torch.Tensor) -> bool:
    if triton is None or torch_npu is None or torch.compiler.is_compiling():
        return False
    if _get_current_dispatch_mode() is not None:
        return False
    tensors = (states, update, post)
    if any(type(t) is not torch.Tensor for t in tensors):
        return False
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        return False
    dev = states.device
    if dev.type != "npu" or any(t.device != dev for t in tensors):
        return False
    if states.dtype not in _SUPPORTED_ACT_DTYPES or update.dtype != states.dtype or post.dtype not in _SUPPORTED_ACT_DTYPES:
        return False
    if states.ndim != 3 or update.ndim != 2 or post.ndim != 2:
        return False
    n, streams, width = states.shape
    if streams != 2 or width <= 0 or update.shape != (n, width) or post.shape != (n, 2):
        return False
    if states.stride(-1) != 1 or not update.is_contiguous() or post.stride(-1) != 1:
        return False
    if any(not _is_plain_npu_nd(t) for t in tensors):
        return False
    return True


def _launch_ihc_write_npu(states: torch.Tensor, update: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
    n, streams, width = states.shape
    out = states.new_empty(n, streams, width)
    if n == 0:
        return out
    block_d = min(_BLOCK_D, triton.next_power_of_2(width))
    if block_d < 64:
        block_d = 64
    num_cores = _npu_vector_core_count(states.device.index or 0)
    total_tasks = triton.cdiv(n, _BLOCK_M) * triton.cdiv(width, block_d)
    grid = min(num_cores, total_tasks)
    with torch.npu.device(states.device):
        _ihc_write_npu_kernel[(grid,)](
            states,
            update,
            post,
            out,
            n,
            width,
            states.stride(0),
            states.stride(1),
            post.stride(0),
            BLOCK_M=_BLOCK_M,
            BLOCK_D=block_d,
            num_programs=grid,
            enable_fp_fusion=False,
        )
    return out


def try_ihc_write(states: torch.Tensor, update: torch.Tensor, post: torch.Tensor) -> torch.Tensor | None:
    if not can_use_ihc_write_npu(states, update, post):
        return None
    return _launch_ihc_write_npu(states, update, post)


def ihc_write_npu(states: torch.Tensor, update: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
    if not can_use_ihc_write_npu(states, update, post):
        raise ValueError("Unsupported inputs for Ascend NPU iHC write")
    return _launch_ihc_write_npu(states, update, post)


__all__ = [
    "can_use_ihc_read_mix_npu",
    "can_use_ihc_write_npu",
    "ihc_read_mix_npu",
    "ihc_write_npu",
    "try_ihc_read_mix",
    "try_ihc_write",
]
