# SPDX-License-Identifier: Apache-2.0
"""Block-sparse SageAttention 2 backend for MAGI-2 on H100."""

import torch
import triton
import triton.language as tl

from ..sage_attn2 import is_supported
from ..sage_attn2.sm90 import _quant_v_per_channel_fp8_kernel
from .selector import MAX_KV_TOKENS, _pool, _rank, protected_blocks, select_blocks
from .sm90 import launch_sparse

__all__ = ["MAX_KV_TOKENS", "protected_blocks", "sage_attn2_sparse", "select_blocks"]


@triton.jit
def _reduce_kv(K, V, SumK, MaxV, n, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    t = b * BLOCK + tl.arange(0, BLOCK)
    d = tl.arange(0, 128)
    off = t[:, None] * 128 + d[None, :]
    k = tl.load(K + off, mask=t[:, None] < n, other=0.0)
    v = tl.load(V + off, mask=t[:, None] < n, other=0.0)
    tl.store(SumK + b * 128 + d, tl.sum(k.to(tl.float32), 0))
    tl.store(MaxV + b * 128 + d, tl.max(tl.abs(v), 0))


@triton.jit
def _finish_kv(SumK, MaxV, KM, VS, n, blocks, WIDTH: tl.constexpr):
    t = tl.arange(0, WIDTH)
    d = tl.program_id(0) * 8 + tl.arange(0, 8)
    offset = t[:, None] * 128 + d[None, :]
    k = tl.load(SumK + offset, mask=t[:, None] < blocks, other=0.0)
    v = tl.load(MaxV + offset, mask=t[:, None] < blocks, other=0.0)
    tl.store(KM + d, tl.sum(k, 0) / n)
    tl.store(VS + d, tl.maximum(tl.max(v, 0).to(tl.float32) / 448.0, 1e-7))


def _kv_stats(k, v):
    """Compute the Smooth-K center and FP8 channel scales without an abs(V) buffer."""
    block = 256
    n = k.shape[1]
    blocks = triton.cdiv(n, block)
    sums = k.new_empty((blocks, 128), dtype=torch.float32)
    maxima = torch.empty_like(sums)
    center = k.new_empty((1, 1, 1, 128))
    vs = v.new_empty((128,), dtype=torch.float32)
    _reduce_kv[(blocks,)](k, v, sums, maxima, n, BLOCK=block, num_warps=4)
    _finish_kv[(16,)](sums, maxima, center, vs, n, blocks, WIDTH=triton.next_power_of_2(blocks), num_warps=8)
    return center, vs


def prepare(q, k, v, scale, sinks):
    n = q.size(1)
    center, vs = _kv_stats(k, v)
    qm, qi, qs, lc = _pool(q, center, True, scale, True)
    km, ki, ks, _ = _pool(k, center, False, scale, True)
    padded = ki.size(0)
    vf = v.new_empty((128, padded), dtype=torch.float8_e4m3fn)
    _quant_v_per_channel_fp8_kernel[(padded // 64,)](v, vs, vf, v.stride(1), n, padded, BT=64, D=128, num_warps=4)
    state = {
        "q_int8": qi,
        "k_int8": ki,
        "v_fp8": vf,
        "q_scale": qs,
        "k_scale": ks,
        "v_scale": vs,
        "lse_correction": lc,
        "sinks_f32": sinks.float().contiguous(),
        "qo_len": n,
        "qo_pad_len": qi.size(1),
    }
    return state, qm, km


def sage_attn2_sparse(q, k, v, sinks, used, softmax_scale, *, sparsity=0.8, protected=None):
    """Compute attention with a fixed block budget per query tile after SP exchange.

    For packed MAGI-2, pass the request's protected_blocks() mask. Omitting
    it selects by score and locality only and disables video mass correction.
    """
    if not (0 < used <= min(q.shape[0], MAX_KV_TOKENS)) or not is_supported(q, k, v, sinks):
        raise ValueError(f"Sparse Sage2 requires 1–{MAX_KV_TOKENS} valid tokens, a 132-SM Hopper GPU and contiguous BF16 MAGI-2 Q/K/V with 8 query heads, 1 KV head, head dim 128 and sinks")
    state, qm, km = prepare(q[None, :used], k[None, :used], v[None, :used], softmax_scale, sinks.reshape(-1))
    ids, scales, correction = _rank(qm, km, q.size(1), used, sparsity, softmax_scale, protected, state["k_scale"])
    del qm, km
    out = torch.empty_like(q)
    launch_sparse(state, ids, out[:used], scales, correction)
    out[used:].zero_()
    return out
