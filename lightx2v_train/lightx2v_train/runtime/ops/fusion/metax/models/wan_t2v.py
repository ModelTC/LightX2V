"""MetaX native Wan training RoPE from the C500 video study."""

import torch
import triton
import triton.language as tl

from ..complex_rope import _bf16_payload


@triton.jit
def _rotate_wan(
    Query,
    Key,
    RotatedQuery,
    RotatedKey,
    Frequencies,
    pair_count,
    grid_height,
    grid_width,
    HEADS: tl.constexpr,
    HALF: tl.constexpr,
    BACKWARD: tl.constexpr,
    TILE: tl.constexpr,
):
    pair = tl.program_id(0) * TILE + tl.arange(0, TILE)
    token = pair // (HEADS * HALF)
    channel = pair % HALF
    is_query = tl.program_id(1) == 0
    source = tl.where(is_query, Query, Key) + pair * 2
    destination = tl.where(is_query, RotatedQuery, RotatedKey) + pair * 2
    valid = pair < pair_count

    spatial: tl.constexpr = HALF // 3
    temporal: tl.constexpr = HALF - 2 * spatial
    position = tl.where(
        channel < temporal,
        token // (grid_height * grid_width),
        tl.where(channel < temporal + spatial, token // grid_width % grid_height, token % grid_width),
    )
    frequency = 2 * (position * HALF + channel)
    cosine = tl.load(Frequencies + frequency, mask=valid, other=0)
    sine = tl.load(Frequencies + frequency + 1, mask=valid, other=0)
    even = tl.load(source, mask=valid, other=0).to(tl.float32).to(tl.float64)
    odd = tl.load(source + 1, mask=valid, other=0).to(tl.float32).to(tl.float64)
    if BACKWARD:
        rotated_even = even * cosine + odd * sine
        rotated_odd = odd * cosine - even * sine
    else:
        rotated_even = even * cosine - odd * sine
        rotated_odd = odd * cosine + even * sine

    destination = destination.to(tl.pointer_type(tl.uint16))
    tl.store(destination, _bf16_payload(rotated_even).to(tl.uint16), mask=valid)
    tl.store(destination + 1, _bf16_payload(rotated_odd).to(tl.uint16), mask=valid)


def _rotate(query, key, frequencies, height, width, *, backward):
    heads, head_dim = query.shape[-2:]
    query_out = torch.empty_like(query, memory_format=torch.contiguous_format)
    key_out = torch.empty_like(key, memory_format=torch.contiguous_format)
    pair_count = query.numel() // 2
    tile = 256
    _rotate_wan[(triton.cdiv(pair_count, tile), 2)](
        query.contiguous(),
        key.contiguous(),
        query_out,
        key_out,
        frequencies,
        pair_count,
        height,
        width,
        heads,
        head_dim // 2,
        backward,
        tile,
        enable_fp_fusion=False,
    )
    return query_out, key_out


class _VideoQKRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, frequencies, height, width):
        ctx.save_for_backward(frequencies)
        ctx.grid = (height, width)
        return _rotate(query, key, frequencies, height, width, backward=False)

    @staticmethod
    def backward(ctx, grad_query, grad_key):
        (frequencies,) = ctx.saved_tensors
        query, key = _rotate(grad_query, grad_key, frequencies, *ctx.grid, backward=True)
        return query, key, None, None, None


def apply_rotary_qk(query, key, grid_sizes, frequencies, *, eager):
    if (
        not query.is_cuda
        or query.ndim != 4
        or query.shape != key.shape
        or query.size(0) != 1
        or not query.size(1)
        or query.size(-1) % 2
        or query.dtype != torch.bfloat16
        or key.dtype != query.dtype
        or query.device != key.device
        or grid_sizes.device.type != "cpu"
        or grid_sizes.shape != (1, 3)
        or frequencies.dtype != torch.complex128
        or frequencies.device != query.device
        or frequencies.requires_grad
        or not frequencies.is_contiguous()
        or frequencies.ndim != 2
        or frequencies.size(1) != query.size(-1) // 2
    ):
        return eager(query, grid_sizes, frequencies), eager(key, grid_sizes, frequencies)
    frames, height, width = grid_sizes[0].tolist()
    if frames * height * width != query.size(1) or max(frames, height, width) > frequencies.size(0):
        return eager(query, grid_sizes, frequencies), eager(key, grid_sizes, frequencies)
    return _VideoQKRoPE.apply(query, key, torch.view_as_real(frequencies), height, width)


def configure(transformer, features):
    if "video_qk_rope" in features:
        for block in transformer.blocks:
            block.self_attn.rope_apply_qk = apply_rotary_qk
