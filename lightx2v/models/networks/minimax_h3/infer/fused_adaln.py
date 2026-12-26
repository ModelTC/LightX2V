"""Indexed BF16 modulation for the MiniMax-H3 audio/video transformer."""

import torch
import triton
import triton.language as tl


@triton.jit
def _adaln_kernel(x, weight, scale, shift, indices, branch, gate, residual, out, WIDTH: tl.constexpr, TABLE_STRIDE: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < WIDTH
    offsets = row * WIDTH + cols
    table_offsets = tl.load(indices + row) * TABLE_STRIDE + cols

    data = tl.load(x + offsets, mask, 0).to(tl.float32)
    if branch is not None:
        update = tl.load(branch + offsets, mask, 0).to(tl.float32)
        gate_value = tl.load(gate + table_offsets, mask, 0).to(tl.float32)
        data = (data + update * gate_value).to(tl.bfloat16)
        tl.store(residual + offsets, data, mask)
        data = data.to(tl.float32)

    inv_rms = tl.rsqrt(tl.sum(data * data, axis=0) / WIDTH + EPS)
    norm_weight = tl.load(weight + cols, mask, 0).to(tl.float32)
    scale_value = tl.load(scale + table_offsets, mask, 0).to(tl.float32)
    shift_value = tl.load(shift + table_offsets, mask, 0).to(tl.float32)
    modulated = (data * inv_rms * norm_weight) * (1.0 + scale_value) + shift_value
    tl.store(out + offsets, modulated, mask)


def fused_adaln(norm, x, shift, scale, indices, branch=None, gate=None):
    """Optionally gate the attention residual, then apply RMSNorm and AdaLN."""
    rows, width = x.shape
    out = torch.empty_like(x)
    residual = torch.empty_like(x) if branch is not None else None
    block = triton.next_power_of_2(width)
    _adaln_kernel[(rows,)](x, norm._get_actual_weight(), scale, shift, indices, branch, gate, residual, out, width, scale.stride(0), norm.eps, block, num_warps=8)
    return (x if branch is None else residual), out
