# SPDX-License-Identifier: Apache-2.0
"""MLU kernels for the upstream MAGI-2 Dev transformer.

Add MAGI-2-main to sys.path before calling install(). Only two upstream
functions change. In particular, routing, Ulysses and EP collectives stay
in the original model, as do all parameter names and checkpoint layouts.
"""

from __future__ import annotations

import os
import warnings
from functools import lru_cache, wraps

import torch


@lru_cache(maxsize=1)
def _mlu_ops():
    if os.environ.get("MAGI2_DEV_TORCH_ONLY") == "1":
        return None
    try:
        import torch_mlu_ops

        return torch_mlu_ops
    except (ImportError, OSError) as exc:
        warnings.warn(f"MAGI-2 Dev: torch_mlu_ops unavailable, using PyTorch ({exc})", stacklevel=2)
        return None


def _unsupported(kernel: str, exc: Exception):
    # Keep device failures, bad allocations and unexpected runtime errors visible.
    if isinstance(exc, RuntimeError) and not isinstance(exc, NotImplementedError):
        if not any(word in str(exc).lower() for word in ("unsupported", "not support", "not implemented")):
            raise exc
    warnings.warn(f"MAGI-2 Dev: {kernel} unavailable, falling back to PyTorch ({exc})", stacklevel=2)


def _streaming_attention(q, k, v, sinks, query_block=256, key_block=2048):
    """Online softmax over key tiles, followed by the upstream LSE sink correction."""
    rows, heads, dim = q.shape
    groups = k.shape[1]
    repeat = heads // groups
    out = torch.empty_like(q)
    for start in range(0, rows, query_block):
        query = q[start : start + query_block]
        size = query.size(0)
        # Put each group's query heads next to each other, keeping K and V shared.
        query = query.float().view(size, groups, repeat, dim).transpose(0, 1).reshape(groups, size * repeat, dim)
        sink = sinks.float().view(groups, 1, repeat).expand(-1, size, -1).reshape(groups, size * repeat, 1)
        peak = torch.full_like(sink, -torch.inf)
        denom = torch.zeros_like(peak)
        acc = torch.zeros_like(query)
        for offset in range(0, k.shape[0], key_block):
            key = k[offset : offset + key_block].float().permute(1, 2, 0)
            value = v[offset : offset + key_block].float().transpose(0, 1)
            scores = torch.bmm(query, key).mul_(dim**-0.5)
            new_peak = torch.maximum(peak, scores.amax(dim=-1, keepdim=True))
            rescale = (peak - new_peak).exp()
            weights = scores.sub_(new_peak).exp_()
            denom = denom * rescale + weights.sum(dim=-1, keepdim=True)
            acc = acc * rescale + torch.bmm(weights, value)
            peak = new_peak
        # FlashAttention rounds its output to the input dtype *before* rescaling.
        scale = torch.sigmoid(peak + denom.log() - sink)
        result = (acc / denom).to(q.dtype).float() * scale
        out[start : start + size] = result.reshape(groups, size, repeat, dim).transpose(0, 1).reshape(size, heads, dim)
    return out


def _flash_attention(ops, q, k, v, sinks):
    # The MLU flash_attn package can return a 2D LSE unlike the upstream CUDA
    # implementation. torch_mlu_ops in padded mode specifies [B, Hq, Tq].
    out, lse = ops.flash_attention(
        q=q.unsqueeze(0).contiguous(),
        k=k.unsqueeze(0).contiguous(),
        v=v.unsqueeze(0).contiguous(),
        out=None,
        cu_seq_lens_q=None,
        cu_seq_lens_kv=None,
        alibi_slope=None,
        attn_bias=None,
        max_seq_len_q=q.shape[0],
        max_seq_len_kv=k.shape[0],
        softmax_scale=q.shape[-1] ** -0.5,
        is_causal=False,
        compute_dtype=torch.float32,
        return_lse=True,
        out_dtype=q.dtype,
    )
    if lse.shape != (1, q.shape[1], q.shape[0]):
        raise NotImplementedError(f"unexpected flash_attention LSE shape {lse.shape}")
    scale = torch.sigmoid(lse[0].T.float() - sinks.float())
    return (out[0].float() * scale.unsqueeze(-1)).to(q.dtype)


def attention_with_sinks(q, k, v, sinks, valid):
    """Attend to valid tokens only, with a learned per-query-head sink logit."""
    if not 0 <= valid <= q.size(0) or q.size(1) % k.size(1) or k.shape != v.shape or k.size(0) < valid:
        raise ValueError(f"invalid GQA inputs: {q.shape=}, {k.shape=}, {v.shape=}, {valid=}")
    if valid == 0:
        return torch.zeros_like(q)
    args = (q[:valid], k[:valid], v[:valid], sinks)
    ops = _mlu_ops() if q.device.type == "mlu" else None
    out = None
    if ops is not None:
        try:
            out = _flash_attention(ops, *args)
        except (AttributeError, TypeError, RuntimeError) as exc:
            _unsupported("flash_attention", exc)
    if out is None:
        out = _streaming_attention(*args)
    if valid == q.size(0):
        return out
    return torch.cat((out, torch.zeros_like(q[valid:])), dim=0)


def _grouped_experts(ops, moe, x, probs, ids, chunk_size):
    """Execute each local head's experts without materializing repeated weights.

    x is [tokens, local heads, head dim] after EP exchange. probs and ids are
    [local heads, tokens, top_k]. Every token selects at most once per expert.
    """
    from inference.model.magi2 import swiglu7

    out = torch.zeros_like(x)
    experts = moe.num_experts
    for head in range(min(moe.local_heads, moe.num_heads - moe.head_start)):
        sl = slice(head * experts, (head + 1) * experts)
        for start in range(0, x.size(0), chunk_size):
            block = slice(start, start + chunk_size)
            inputs = x[block, head].contiguous()
            weights = probs[head, block].float().contiguous()
            expert_ids = ids[head, block].to(torch.int32).contiguous()
            expand, combine, counts, _ = ops.moe_gen_idx(expert_ids, experts)
            # Both checkpoint matrices are [expert, out, in] (trans_b=True).
            # The first GEMM gathers token rows directly using the expansion map.
            rows = inputs.size(0)
            up = ops.group_gemm(inputs, moe.W_gate_up[sl], counts, expand, None, None, None, rows)
            # MAGI-2 clamps both branches and uses sigmoid(1.702 * gate)
            # and (linear + 1), which plain fused SiLU does not implement.
            hidden = swiglu7(up).to(x.dtype)
            del up
            down = ops.group_gemm(hidden, moe.W_down[sl], counts, None, None, None, None, rows)
            del hidden
            out[block, head] = ops.moe_combine_result(down, weights, combine, None, None, 0, experts)
            del down
    return out


def install():
    """Install once per process. Can be called before or after importing the model."""
    from inference.model import magi2

    if magi2.attention_with_sinks is attention_with_sinks:
        return magi2

    original = magi2.MultiHeadMoE._experts
    chunk_size = int(os.environ.get("MAGI2_DEV_MOE_CHUNK_SIZE", "4096"))
    if chunk_size <= 0:
        raise ValueError("MAGI2_DEV_MOE_CHUNK_SIZE must be positive")

    @wraps(original)
    def experts(self, x, probs, ids):
        ops = _mlu_ops() if x.device.type == "mlu" else None
        if ops is not None:
            try:
                return _grouped_experts(ops, self, x, probs, ids, chunk_size)
            except (AttributeError, TypeError, RuntimeError) as exc:
                _unsupported("grouped MoE", exc)
        if x.size(0) <= chunk_size:
            return original(self, x, probs, ids)
        out = torch.empty_like(x)
        for start in range(0, x.size(0), chunk_size):
            block = slice(start, start + chunk_size)
            out[block] = original(self, x[block], probs[:, block], ids[:, block])
        return out

    magi2.attention_with_sinks = attention_with_sinks
    magi2.MultiHeadMoE._experts = experts
    return magi2
