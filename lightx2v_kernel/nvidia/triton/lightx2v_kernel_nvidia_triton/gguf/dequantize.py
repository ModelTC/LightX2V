"""Decode GGML blocks directly into the requested dense output dtype."""

import torch
import triton
import triton.language as tl

# GGML wire identifiers map to (logical columns, bytes) per block.
_BLOCKS = {2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 14: (256, 210)}


@triton.jit
def _fp16_le(p):
    lo = tl.load(p).to(tl.uint16)
    hi = tl.load(p + 1).to(tl.uint16)
    return (lo | (hi << 8)).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _unpack(W, Y, row_stride, width, offset, FORMAT: tl.constexpr, BLOCK: tl.constexpr, SIZE: tl.constexpr, TILE: tl.constexpr):
    # TP windows can start inside a block. Load complete boundary blocks
    # without materializing padding or a separate high-precision matrix.
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    valid = col < width
    i = tl.where(valid, col + offset, 0)
    p = W + row * row_stride + (i // BLOCK) * SIZE
    idx = i % BLOCK

    if FORMAT == 14:  # Q6_K: 128 low bytes, 64 high bytes, 16 signed scales, d
        half = idx // 128
        low = tl.load(p + half * 64 + idx % 64).to(tl.int32)
        high = tl.load(p + 128 + half * 32 + idx % 32).to(tl.int32)
        lo = (low >> (((idx // 64) % 2) * 4)) & 15
        hi = (high >> (((idx // 32) % 4) * 2)) & 3
        q = (lo | (hi << 4)) - 32
        s = tl.load(p + 192 + idx // 16).to(tl.int8).to(tl.float32)
        values = _fp16_le(p + 208) * s * q.to(tl.float32)
    elif FORMAT == 8:  # Q8_0
        q = tl.load(p + 2 + idx).to(tl.int8)
        values = _fp16_le(p) * q.to(tl.float32)
    else:
        # In Q4 and Q5 the last 16 bytes encode paired low nibbles.
        low = tl.load(p + SIZE - 16 + idx % 16).to(tl.int32)
        q = (low >> ((idx // 16) * 4)) & 15
        if FORMAT == 6 or FORMAT == 7:
            high = tl.load(p + SIZE - 20 + idx // 8).to(tl.int32)
            q = q | (((high >> (idx % 8)) & 1) << 4)
        if FORMAT == 2:  # Q4_0
            q -= 8
        elif FORMAT == 6:  # Q5_0
            q -= 16
        values = _fp16_le(p) * q.to(tl.float32)
        if FORMAT == 3 or FORMAT == 7:  # Q4_1, Q5_1
            values += _fp16_le(p + 2)
    tl.store(Y + row * width + col, values, valid)


@torch.library.custom_op("lxv_triton::gguf_dequantize", mutates_args=(), device_types="cuda")
def gguf_dequantize(weight: torch.Tensor, qtype: int, width: int, offset: int, dtype: torch.dtype) -> torch.Tensor:
    """Unpack a 2D uint8 matrix with a per-row leading column offset."""
    if qtype not in _BLOCKS:
        raise ValueError(f"Unsupported packed GGML type {qtype}")
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError(f"Unsupported GGML output dtype {dtype}")
    block, size = _BLOCKS[qtype]
    if weight.ndim != 2 or weight.dtype != torch.uint8 or weight.stride(1) != 1:
        raise ValueError("GGML weights must be uint8 [rows, bytes] with contiguous blocks")
    if width <= 0 or not 0 <= offset < block or weight.shape[1] != triton.cdiv(width + offset, block) * size:
        raise ValueError("Invalid GGML block extent")
    rows = weight.shape[0]
    out = weight.new_empty((rows, width), dtype=dtype)
    if rows:
        with torch.cuda.device(weight.device):
            _unpack[(rows, triton.cdiv(width, 512))](weight, out, weight.stride(0), width, offset, qtype, block, size, 512)
    return out


@gguf_dequantize.register_fake
def _fake(weight, qtype, width, offset, dtype):
    return weight.new_empty((weight.shape[0], width), dtype=dtype)
