"""Partial H3 RoPE with Solar's checkpoint-dtype intermediate rounding."""

import torch
import triton
import triton.language as tl

from lightx2v.common.ops.rope import RopeTemplate
from lightx2v.utils.registry_factory import ROPE_REGISTER


def rotary_torch(x, cos, sin):
    width = cos.shape[-1]
    leading, trailing = x[..., :width], x[..., width:]
    left, right = leading.chunk(2, dim=-1)
    rotated = torch.cat((-right, left), dim=-1)
    return torch.cat((leading * cos.to(x.dtype)[:, None] + rotated * sin.to(x.dtype)[:, None], trailing), dim=-1).contiguous()


@triton.jit
def _rotary_kernel(X, Cos, Sin, Out, HEADS: tl.constexpr, WIDTH: tl.constexpr, ROTARY: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    token = row // HEADS
    col = tl.arange(0, BLOCK)
    valid = col < WIDTH
    leading = col < ROTARY
    x = tl.load(X + row * WIDTH + col, valid, other=0)
    partner = tl.where(col < ROTARY // 2, col + ROTARY // 2, col - ROTARY // 2)
    rotated = tl.load(X + row * WIDTH + partner, leading, other=0)
    rotated = tl.where(col < ROTARY // 2, -rotated, rotated).to(x.dtype)
    cos = tl.load(Cos + token * ROTARY + col, leading, other=0).to(x.dtype)
    sin = tl.load(Sin + token * ROTARY + col, leading, other=0).to(x.dtype)
    # Upstream casts sin/cos, rounds each product, and then rounds the sum.
    # The shared H3 FP32 RoPE intentionally has different precision semantics.
    first = (x.to(tl.float32) * cos.to(tl.float32)).to(x.dtype).to(tl.float32)
    second = (rotated.to(tl.float32) * sin.to(tl.float32)).to(x.dtype).to(tl.float32)
    result = tl.where(leading, first + second, x.to(tl.float32))
    tl.store(Out + row * WIDTH + col, result, valid)


@torch.library.custom_op("lightx2v_solar::rotary", mutates_args=(), device_types=("cuda", "xpu"))
def rotary_cuda(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x, cos, sin = x.contiguous(), cos.contiguous(), sin.contiguous()
    output = torch.empty_like(x)
    tokens, heads, width = x.shape
    with torch.get_device_module(x.device).device(x.device):
        _rotary_kernel[(tokens * heads,)](x, cos, sin, output, heads, width, cos.shape[-1], triton.next_power_of_2(width), enable_fp_fusion=False)
    return output


@rotary_cuda.register_fake
def _rotary_fake(x, cos, sin):
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


@ROPE_REGISTER("solarrenderer_rope")
class SolarRope(RopeTemplate):
    """Preserve the input dtype at every upstream RoPE arithmetic boundary."""

    def __init__(self, layout="split_half", compute_dtype=torch.float32):
        super().__init__(layout=layout, compute_dtype=compute_dtype)
        if layout != "split_half":
            raise ValueError("Solar RoPE requires split_half layout")

    def apply_single(self, x, freqs, rotary_dim=None, **kwargs):
        cos, sin = freqs
        width = cos.shape[-1]
        if cos.shape != sin.shape or cos.ndim != 2 or x.ndim != 3 or cos.shape[0] != x.shape[0] or width <= 0 or width > x.shape[-1] or width % 2 or (rotary_dim is not None and rotary_dim != width):
            raise ValueError("Solar RoPE requires [tokens,heads,channels] and matching [tokens,even_rotary_channels] sin/cos")
        return rotary_cuda(x, cos, sin) if x.device.type in ("cuda", "xpu") else rotary_torch(x, cos, sin)

    def apply(self, query, key, freqs, rotary_dim=None, **kwargs):
        return self.apply_single(query, freqs, rotary_dim), self.apply_single(key, freqs, rotary_dim)
