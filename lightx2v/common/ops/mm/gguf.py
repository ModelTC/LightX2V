"""CUDA linear layers over GGML block-quantized rows."""

import torch
from gguf import GGML_QUANT_SIZES
from sgl_kernel import ggml_dequantize
from torch import nn


def _ggml_dequantize_fake(weight, qtype, rows, columns, dtype):
    return weight.new_empty((rows, columns), dtype=dtype or torch.float16)


_dequantize_op = torch.ops.sgl_kernel.ggml_dequantize.default
if not _dequantize_op.has_kernel_for_dispatch_key("Meta"):
    torch.library.register_fake(_dequantize_op, _ggml_dequantize_fake)


def gguf_block_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, qtype: int, row_rank: int) -> torch.Tensor:
    block, size = GGML_QUANT_SIZES[qtype]
    rows, nbytes = weight.shape
    width = x.shape[-1]
    offset = (row_rank * width) % block
    blocks = (offset + width + block - 1) // block
    if weight.dtype != torch.uint8 or nbytes != blocks * size:
        raise ValueError(f"Invalid GGML type {qtype} weight {weight.shape} ({weight.dtype}) for input {x.shape} and block offset {offset}")
    padded_width = blocks * block
    dense = ggml_dequantize(weight, qtype, rows, padded_width, x.dtype)
    return nn.functional.linear(x, dense.narrow(1, offset, width), bias.to(x.dtype) if bias is not None else None)


class GGUFLinear(nn.Module):
    def __init__(self, in_features, out_features, *, bias, dtype, qtype):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.qtype = qtype
        block, size = GGML_QUANT_SIZES[qtype]
        self.register_buffer("weight", torch.empty(out_features, in_features // block * size, dtype=torch.uint8))
        self.register_buffer("bias", torch.empty(out_features, dtype=dtype) if bias else None)

    def forward(self, x):
        return gguf_block_linear(x, self.weight, self.bias, self.qtype, 0)
