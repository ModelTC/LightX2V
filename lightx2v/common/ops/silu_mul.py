"""SwiGLU for separate projections or two views of one packed projection."""

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import _get_current_dispatch_mode

from ._triton import TRITON_POINTWISE_DEVICES, is_plain_npu_nd, npu_num_vectorcore, tl, triton

if triton is not None:

    @triton.jit
    def _silu_mul_kernel(Gate, Value, Out, WIDTH: tl.constexpr, GATE_STRIDE: tl.constexpr, VALUE_STRIDE: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = col < WIDTH
        gate = tl.load(Gate + row * GATE_STRIDE[0] + col * GATE_STRIDE[1], mask, 0).to(tl.float32)
        value = tl.load(Value + row * VALUE_STRIDE[0] + col * VALUE_STRIDE[1], mask, 0).to(tl.float32)
        activated = gate * tl.sigmoid(gate)
        tl.store(Out + row * WIDTH + col, activated * value, mask)

    @triton.jit(do_not_specialize=["rows", "num_programs"])
    def _silu_mul_npu_kernel(
        Gate,
        Value,
        Out,
        rows,
        num_programs,
        WIDTH: tl.constexpr,
        GATE_STRIDE_R,
        VALUE_STRIDE_R,
        BLOCK: tl.constexpr,
        TILES_PER_ROW: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        total_tiles = rows.to(tl.int64) * TILES_PER_ROW
        c_offs = tl.arange(0, BLOCK)
        tile_idx = pid
        while tile_idx < total_tiles:
            row = tile_idx // TILES_PER_ROW
            tile = (tile_idx % TILES_PER_ROW).to(tl.int32)
            col = tile * BLOCK + c_offs
            mask = col < WIDTH
            gate_row_ptr = Gate + row * GATE_STRIDE_R
            value_row_ptr = Value + row * VALUE_STRIDE_R
            gate = tl.load(gate_row_ptr + col, mask, 0).to(tl.float32)
            value = tl.load(value_row_ptr + col, mask, 0).to(tl.float32)
            activated = gate * tl.sigmoid(gate)
            tl.store(Out + row * WIDTH + col, activated * value, mask)
            tile_idx += num_programs


def _can_use_silu_mul_npu(gate: torch.Tensor, value: torch.Tensor) -> bool:
    return (
        triton is not None
        and gate.ndim == 2
        and value.shape == gate.shape
        and value.dtype == gate.dtype
        and gate.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and gate.stride(-1) == 1
        and value.stride(-1) == 1
        and not torch.is_grad_enabled()
        and is_plain_npu_nd(gate, value)
    )


def fused_silu_mul(gate, value):
    """Compute value * SiLU(gate) for equally shaped [tokens, channels] projections."""
    if gate.device.type == "npu":
        if not _can_use_silu_mul_npu(gate, value):
            return value * F.silu(gate)
        rows, width = gate.shape
        output = torch.empty((rows, width), dtype=gate.dtype, device=gate.device)
        if output.numel() == 0:
            return output
        block = 2048 if gate.dtype == torch.float32 else 4096
        if width < block:
            block = max(16, triton.next_power_of_2(width))
        tiles_per_row = triton.cdiv(width, block)
        dev_idx = gate.device.index if gate.device.index is not None else torch.npu.current_device()
        num_programs = min(npu_num_vectorcore(dev_idx) * 8, rows * tiles_per_row, 65535)
        with torch.get_device_module(gate.device).device(gate.device):
            _silu_mul_npu_kernel[(num_programs,)](
                gate,
                value,
                output,
                rows,
                num_programs,
                WIDTH=width,
                GATE_STRIDE_R=gate.stride(0),
                VALUE_STRIDE_R=value.stride(0),
                BLOCK=block,
                TILES_PER_ROW=tiles_per_row,
            )
        return output

    rows, width = gate.shape
    output = gate.new_empty((rows, width))
    kernel = _silu_mul_kernel
    if torch.compiler.is_compiling() or _get_current_dispatch_mode() is not None:
        kernel = torch.library.wrap_triton(kernel)
    with torch.get_device_module(gate.device).device(gate.device):
        kernel[(rows, triton.cdiv(width, 1024))](gate, value, output, width, gate.stride(), value.stride(), 1024)
    return output


def silu_mul(gate, value):
    if gate.dtype == torch.bfloat16 and gate.device.type in TRITON_POINTWISE_DEVICES:
        return fused_silu_mul(gate, value)
    return value * F.silu(gate)
