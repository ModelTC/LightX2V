"""SwiGLU for separate projections or two views of one packed projection."""

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import _get_current_dispatch_mode

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _silu_mul_kernel(Gate, Value, Out, WIDTH: tl.constexpr, GATE_STRIDE: tl.constexpr, VALUE_STRIDE: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = col < WIDTH
        gate = tl.load(Gate + row * GATE_STRIDE[0] + col * GATE_STRIDE[1], mask, 0).to(tl.float32)
        value = tl.load(Value + row * VALUE_STRIDE[0] + col * VALUE_STRIDE[1], mask, 0).to(tl.float32)
        # Match the intermediate dtype of eager SiLU before multiplying by value.
        activated = tl.div_rn(gate, 1.0 + tl.exp(-gate)).to(Gate.dtype.element_ty).to(tl.float32)
        tl.store(Out + row * WIDTH + col, activated * value, mask)


def fused_silu_mul(gate, value):
    """Compute value * SiLU(gate) for equally shaped [tokens, channels] projections."""
    rows, width = gate.shape
    output = gate.new_empty((rows, width))
    kernel = _silu_mul_kernel
    if torch.compiler.is_compiling() or _get_current_dispatch_mode() is not None:
        kernel = torch.library.wrap_triton(kernel)
    with torch.get_device_module(gate.device).device(gate.device):
        kernel[(rows, triton.cdiv(width, 1024))](gate, value, output, width, gate.stride(), value.stride(), 1024, enable_fp_fusion=False)
    return output


def silu_mul(gate, value):
    # The Triton exponential matches eager SiLU after BF16 rounding.
    if gate.device.type != "cpu" and gate.dtype == torch.bfloat16 and triton is not None:
        return fused_silu_mul(gate, value)
    return value * F.silu(gate)
