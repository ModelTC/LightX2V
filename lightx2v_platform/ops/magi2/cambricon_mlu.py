# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 expert and attention kernels for Cambricon MLU."""

from functools import lru_cache, partial

import torch
import torch_mlu_ops as tmo
import triton
import triton.language as tl
from torch_mlu_ops.triton.utils import get_total_core_num

from . import SWIGLU7_ALPHA, SWIGLU7_LIMIT


def clear_cache():
    _sparse_layout.cache_clear()


@triton.jit
def _swiglu7_kernel(x, out, n, width: tl.constexpr, interleaved: tl.constexpr, alpha: tl.constexpr, limit: tl.constexpr, block: tl.constexpr):
    for i in range(tl.program_id(0), tl.cdiv(n, block), tl.num_programs(0)):
        # A Refiner projection can contain more than 2**31 elements.
        offset = i.to(tl.int64) * block
        src = 2 * offset + tl.arange(0, 2 * block)
        dst = offset + tl.arange(0, block)
        full = offset + block <= n
        if full:
            pair = tl.load(x + src)
        else:
            pair = tl.load(x + src, src < 2 * n.to(tl.int64), 0.0)
        if not interleaved:
            pair = tl.permute(tl.reshape(pair, (block // width, 2, width)), (0, 2, 1))
        gate, up = tl.split(tl.reshape(pair, (block, 2)))
        gate = tl.minimum(gate.to(tl.float32), limit)
        up = tl.minimum(limit, tl.maximum(up.to(tl.float32), -limit))
        value = gate * tl.sigmoid(gate * alpha) * (up + 1.0)
        if full:
            tl.store(out + dst, value)
        else:
            tl.store(out + dst, value, dst < n)


def swiglu7(x, interleaved=True):
    width = x.size(-1) // 2
    block = 8192
    if not interleaved and block % width:
        x = torch.stack(x.chunk(2, -1), dim=-1)
        interleaved = True
        x = x.flatten(-2)
    out = x.new_empty((*x.shape[:-1], width))
    _swiglu7_kernel[(get_total_core_num(),)](x.contiguous(), out, out.numel(), width, interleaved, SWIGLU7_ALPHA, SWIGLU7_LIMIT, block, num_warps=1, num_stages=2)
    return out


def _expert_head(x, ids, probs, gate_up, down, interleaved):
    experts = len(gate_up)
    expand, combine, counts, _ = tmo.moe_gen_idx(ids.int().contiguous(), experts)
    hidden = tmo.group_gemm(x.contiguous(), gate_up, counts, expand, None, None, None, len(x))
    act = swiglu7(hidden, interleaved)
    values = tmo.group_gemm(act, down, counts, None, None, None, None, len(x))
    return tmo.moe_combine_result(values, probs, combine, None, None, 0, experts)


def grouped_moe(x, ids, probs, gate_up, down, chunk_size, *, interleaved=False):
    tokens, heads, _ = x.shape
    experts = gate_up.size(0) // heads
    step = chunk_size or max(1, tokens)
    out = torch.empty_like(x)
    for h in range(heads):
        rows = slice(h * experts, (h + 1) * experts)
        for start in range(0, tokens, step):
            chunk = slice(start, start + step)
            out[chunk, h] = _expert_head(x[chunk, h], ids[h, chunk], probs[h, chunk], gate_up[rows], down[rows], interleaved)
    return out


grouped_moe_interleaved = partial(grouped_moe, chunk_size=16384, interleaved=True)


def flash_attention(q, k, v, scale=None, *, with_lse=False, **kwargs):
    if scale is None:
        scale = q.size(-1) ** -0.5
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    # CNNL requires contiguous sequence rows within each KV head for block sparsity.
    if "q2k_block_idx" in kwargs:
        k, v = (x.transpose(0, 1).contiguous()[None].transpose(1, 2) for x in (k, v))
    else:
        k, v = k[None], v[None]
    result = tmo.flash_attention(
        q=q[None],
        k=k,
        v=v,
        out=None,
        cu_seq_lens_q=None,
        cu_seq_lens_kv=None,
        alibi_slope=None,
        attn_bias=None,
        max_seq_len_q=len(q),
        max_seq_len_kv=k.size(1),
        softmax_scale=scale,
        is_causal=False,
        compute_dtype=q.dtype,
        out_dtype=q.dtype,
        return_lse=with_lse,
        **kwargs,
    )
    if with_lse:
        out, lse = result
        return out[0], lse[0].T
    return result[0]


def sink_attention(q, k, v, sinks, used_tokens, softmax_scale):
    used = used_tokens or len(q)
    out = flash_attention(q[:used], k[:used], v[:used], softmax_scale, sink=sinks)
    return torch.nn.functional.pad(out, (0, 0, 0, 0, 0, len(q) - used)) if used < len(q) else out


@lru_cache(maxsize=2)
def _sparse_layout(q_ranges, k_ranges, heads):
    # Refiner video blocks are at most 8x4x4. Pad each one independently for CNNL.
    block = 128
    windows = {}
    for (start, end), span in zip(q_ranges.tolist(), k_ranges.tolist()):
        windows.setdefault((start, end), []).append(span)
    (video, _), ((_, valid),) = windows.popitem()
    blocks = list(windows)
    blocks.extend((lo, min(valid, lo + block)) for lo in range(video, valid, block))
    index = {lo: i for i, (lo, _) in enumerate(blocks)}
    index[valid] = len(blocks)
    spans = [[i for lo, hi in visible for i in range(index[lo], index[hi])] for visible in windows.values()]
    counts = torch.tensor(list(map(len, spans)), dtype=torch.int32)
    stride = int(counts.max())
    sparse = torch.tensor([row + [0] * (stride - len(row)) for row in spans], dtype=torch.int32)
    starts, ends = torch.tensor(blocks).T
    lengths = (ends - starts).int()
    slots = torch.arange(block)
    order = (starts[:, None] + slots).clamp_max_(valid - 1).flatten()
    restore = (slots < lengths[: len(spans), None]).flatten().nonzero().flatten()
    device = q_ranges.device
    indices, counts = (t.to(device)[None, None].expand(1, heads, *t.shape).contiguous() for t in (sparse, counts))
    return video, valid, order.to(device), restore.to(device), indices, counts, lengths.to(device)


def block_attention(q, k, v, q_ranges, k_ranges, softmax_scale):
    video, valid, order, restore, indices, counts, lengths = _sparse_layout(q_ranges, k_ranges, q.size(1))
    query = q.index_select(0, order[: counts.size(-1) * 128])
    keys, values = (x.index_select(0, order) for x in (k, v))
    result = flash_attention(
        query,
        keys,
        values,
        softmax_scale,
        q2k_block_idx=indices,
        q2k_block_num=counts,
        variable_block_sizes=lengths,
        q_block_size=128,
        k_block_size=128,
    )
    out = torch.empty_like(q)
    out[:video] = result.index_select(0, restore)
    out[video:] = flash_attention(q[video:], k[:valid], v[:valid], softmax_scale)
    return out
