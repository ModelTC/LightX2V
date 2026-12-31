# SPDX-License-Identifier: Apache-2.0
import torch
import triton
import triton.language as tl
from torch_mlu_ops.triton.utils import get_total_core_num

SWIGLU7_ALPHA = 1.702
SWIGLU7_LIMIT = 7.0


@triton.jit
def _swiglu7_kernel(
    x_ptr,
    out_ptr,
    num_rows,
    total_tiles,
    width: tl.constexpr,
    alpha: tl.constexpr,
    limit: tl.constexpr,
    rows_per_blk: tl.constexpr,
    block_w: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    w_tiles = tl.cdiv(width, block_w)
    r_offs = tl.arange(0, rows_per_blk).to(tl.int64)
    w_offs = tl.arange(0, block_w).to(tl.int64)

    for tile_id in range(pid, total_tiles, num_progs):
        r_tile = tile_id // w_tiles
        w_tile = tile_id % w_tiles
        # Widen coordinates to int64 before scaling to avoid int32 overflow on large dimensions.
        row_i64 = r_tile.to(tl.int64) * rows_per_blk + r_offs
        col_i64 = w_tile.to(tl.int64) * block_w + w_offs
        mask = (row_i64 < num_rows)[:, None] & (col_i64 < width)[None, :]
        gate_idx = row_i64[:, None] * (2 * width) + col_i64[None, :]
        up_idx = gate_idx + width
        out_idx = row_i64[:, None] * width + col_i64[None, :]

        # Load gate and up as separate unit-stride slices from each row.
        gate = tl.load(x_ptr + gate_idx, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(x_ptr + up_idx, mask=mask, other=0.0).to(tl.float32)
        gate = tl.minimum(gate, limit)
        up = tl.minimum(limit, tl.maximum(up, -limit))
        value = gate * tl.sigmoid(gate * alpha) * (up + 1.0)
        tl.store(out_ptr + out_idx, value.to(out_ptr.dtype.element_ty), mask=mask)


def swiglu7(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 0 or x.size(-1) % 2 != 0:
        raise ValueError(f"swiglu7 expects a tensor with an even last dimension, got shape {tuple(x.shape)}")
    width = x.size(-1) // 2
    out = x.new_empty((*x.shape[:-1], width))
    if out.numel() == 0:
        return out
    x2d = x.contiguous().view(-1, 2 * width)
    num_rows = x2d.size(0)
    block_w = min(2048, triton.next_power_of_2(max(width, 64)))
    rows_per_blk = min(16, 8192 // block_w)
    total_tiles = triton.cdiv(num_rows, rows_per_blk) * triton.cdiv(width, block_w)
    grid = (min(get_total_core_num(), total_tiles),)
    _swiglu7_kernel[grid](
        x2d,
        out.view(num_rows, width),
        num_rows,
        total_tiles,
        width,
        SWIGLU7_ALPHA,
        SWIGLU7_LIMIT,
        rows_per_blk,
        block_w,
        num_warps=1,
        num_stages=2,
    )
    return out
