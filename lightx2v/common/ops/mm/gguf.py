"""CUDA linear layers over GGML block-quantized rows."""

import torch
from gguf import GGML_QUANT_SIZES
from torch import nn

from lightx2v.common.checkpoint.ggml_tensor import GGUF_BLOCK_TYPES, dequantize
from lightx2v_platform.base import global_var


def gguf_block_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, qtype: int, row_rank: int) -> torch.Tensor:
    block, size = GGML_QUANT_SIZES[qtype]
    rows, nbytes = weight.shape
    width = x.shape[-1]
    offset = (row_rank * width) % block
    blocks = (offset + width + block - 1) // block
    if weight.dtype != torch.uint8 or nbytes != blocks * size:
        raise ValueError(f"Invalid GGML type {qtype} weight {weight.shape} ({weight.dtype}) for input {x.shape} and block offset {offset}")
    if weight.is_cuda and global_var.PLATFORM == "cuda" and qtype in GGUF_BLOCK_TYPES.values():
        from lightx2v_kernel_nvidia_triton.gguf import gguf_dequantize

        dense = gguf_dequantize(weight, int(qtype), width, offset, x.dtype)
    else:
        padded = dequantize(weight, qtype, (rows, blocks * block), dtype=torch.float32)
        dense = padded.narrow(1, offset, width).to(x.dtype)
    return nn.functional.linear(x, dense, bias.to(x.dtype) if bias is not None else None)


class GGUFLinear(nn.Module):
    def __init__(self, in_features, out_features, *, bias, dtype, qtype):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.qtype = qtype
        block, size = GGML_QUANT_SIZES[qtype]
        self.register_buffer("weight", torch.empty(out_features, (in_features + block - 1) // block * size, dtype=torch.uint8))
        self.register_buffer("bias", torch.empty(out_features, dtype=dtype) if bias else None)

    def forward(self, x):
        return gguf_block_linear(x, self.weight, self.bias, self.qtype, 0)
