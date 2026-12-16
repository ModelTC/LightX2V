"""Fused query/key rotary embeddings with a training backward."""

import torch
import triton
import triton.language as tl


@triton.jit
def _bf16_payload(value):
    # Round FP32 to BF16 with ties to even, including the interpreter path.
    bits = value.to(tl.float32).to(tl.uint32, bitcast=True)
    upper = bits >> 16
    rounded = (bits + 0x7FFF + (upper & 1)) >> 16
    quiet_nan = upper | 0x40
    return tl.where((bits & 0x7FFFFFFF) > 0x7F800000, quiet_nan, rounded)


@triton.jit
def _rotate_qk(
    Query,
    Key,
    RotatedQuery,
    RotatedKey,
    Frequencies,
    n_pairs,
    HEADS: tl.constexpr,
    HALF: tl.constexpr,
    BACKWARD: tl.constexpr,
    TILE: tl.constexpr,
):
    pair = tl.program_id(0) * TILE + tl.arange(0, TILE)
    token = pair // (HEADS * HALF)
    channel = pair % HALF
    is_query = tl.program_id(1) == 0
    src = tl.where(is_query, Query, Key) + pair * 2
    dst = tl.where(is_query, RotatedQuery, RotatedKey) + pair * 2
    valid = pair < n_pairs

    freq = 2 * (token * HALF + channel)
    cosine = tl.load(Frequencies + freq, mask=valid, other=0)
    sine = tl.load(Frequencies + freq + 1, mask=valid, other=0)
    even = tl.load(src, mask=valid, other=0).to(tl.float32)
    odd = tl.load(src + 1, mask=valid, other=0).to(tl.float32)
    if BACKWARD:
        new_even = even * cosine + odd * sine
        new_odd = odd * cosine - even * sine
    else:
        new_even = even * cosine - odd * sine
        new_odd = odd * cosine + even * sine
    dst_u16 = dst.to(tl.pointer_type(tl.uint16))
    tl.store(dst_u16, _bf16_payload(new_even).to(tl.uint16), mask=valid)
    tl.store(dst_u16 + 1, _bf16_payload(new_odd).to(tl.uint16), mask=valid)


def _rotate(query, key, frequencies, *, backward):
    heads, width = query.shape[-2:]
    q_out, k_out = torch.empty_like(query, memory_format=torch.contiguous_format), torch.empty_like(key, memory_format=torch.contiguous_format)
    n_pairs = query.numel() // 2
    _rotate_qk[(triton.cdiv(n_pairs, 256), 2)](
        query.contiguous(),
        key.contiguous(),
        q_out,
        k_out,
        frequencies,
        n_pairs,
        heads,
        width // 2,
        backward,
        256,
        enable_fp_fusion=False,
    )
    return q_out, k_out


class _ComplexQKRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, frequencies):
        ctx.save_for_backward(frequencies)
        return _rotate(query, key, frequencies, backward=False)

    @staticmethod
    def backward(ctx, grad_query, grad_key):
        (frequencies,) = ctx.saved_tensors
        dq, dk = _rotate(grad_query, grad_key, frequencies, backward=True)
        return dq, dk, None


def _supports_pair(query, key):
    return (
        query.is_cuda
        and query.ndim == 4
        and query.shape == key.shape
        and query.shape[0] == 1
        and query.shape[1] > 0
        and query.shape[-1] % 2 == 0
        and query.dtype == key.dtype == torch.bfloat16
        and query.device == key.device
    )


def complex_qk_rope(query, key, frequencies):
    """Rotate Q and K with a precomputed complex64 table per token."""
    if (
        not _supports_pair(query, key)
        or frequencies.shape != (1, query.size(1), query.size(-1) // 2)
        or frequencies.dtype != torch.complex64
        or frequencies.device != query.device
        or frequencies.requires_grad
        or frequencies.is_conj()
        or not frequencies.is_contiguous()
    ):
        return None
    return _ComplexQKRoPE.apply(query, key, torch.view_as_real(frequencies))
