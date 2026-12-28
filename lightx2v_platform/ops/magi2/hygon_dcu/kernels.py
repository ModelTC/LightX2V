# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 attention, expert routing and two-host exchange on Hygon DCUs."""

from __future__ import annotations

import os
from functools import lru_cache

import torch
import torch.distributed as dist
from loguru import logger

from lightx2v_platform.ops.a2a.hygon_dcu import HygonMagi2Exchange
from lightx2v_platform.ops.moe.hygon_dcu.magi2 import batched_experts, try_packed_heads
from lightx2v_platform.registry_factory import PLATFORM_ATTN_WEIGHT_REGISTER

_exchanges: dict[int, HygonMagi2Exchange] = {}


def register_exchange(group: dist.ProcessGroup, mode: str) -> int:
    from lightx2v.models.networks.magi2.kernels import register_process_group

    # The same process group can serve runners with different transports.
    key = register_process_group(group, transport=mode)
    if key not in _exchanges:
        _exchanges[key] = HygonMagi2Exchange(group, mode)
    return key


def get_ep_exchange(group_key):
    exchange = _exchanges.get(group_key)
    if exchange is None:
        return None

    def start_exchange(send, group, scheme, *, target=None):
        if scheme:
            raise ValueError("Hierarchical EP requires unquantized communication")
        return exchange.start(send, target=target)

    return start_exchange


def get_gate_bf16x3(gate_fp32: torch.Tensor) -> torch.Tensor:
    # DTK routes directly in FP32. No BF16x3 decomposition or gate cache is needed.
    return gate_fp32


def magi2_mh_moe_ranked_op(
    tokens: torch.Tensor,
    gate3: torch.Tensor,
    gate_fp32: torch.Tensor,
    expert_bias: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    score_func: str,
    num_heads: int,
    num_experts: int,
    w13_scale: torch.Tensor | None = None,
    w2_scale: torch.Tensor | None = None,
    activation_qmax: float | None = None,
    reference_precision: bool = False,
) -> torch.Tensor:
    from lightx2v.models.networks.magi2.kernels import _combine_kernel, _route_tokens_torch, _swiglu7_interleaved_torch, swiglu7_interleaved

    if w13.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16 or w13_scale is not None or w2_scale is not None:
        raise ValueError("MAGI-2 on Hygon requires BF16 experts")
    num_tokens, _, head_dim = tokens.shape
    topk_ids, topk_weights = _route_tokens_torch(tokens, gate_fp32, expert_bias, top_k, route_scale, route_norm, score_func, num_heads, num_experts, reference_precision)

    if reference_precision and num_heads in (1, 2) and tokens.is_cuda and os.getenv("MAGI2_FUSED_COMBINE") == "1":
        result = try_packed_heads(tokens, topk_ids, topk_weights, w13, w2, num_experts, _swiglu7_interleaved_torch, swiglu7_interleaved, _combine_kernel)
        if result is not None:
            return result

    out = torch.zeros((num_heads, num_tokens, head_dim), dtype=torch.float32, device=tokens.device)
    for h in range(num_heads):
        h_tok = tokens[:, h, :]
        h_ids = topk_ids[h]
        h_w = topk_weights[h]
        w13_h = w13[h * num_experts : (h + 1) * num_experts]
        w2_h = w2[h * num_experts : (h + 1) * num_experts]
        flat_ids = h_ids.reshape(-1)
        order = torch.argsort(flat_ids, stable=True)
        counts = torch.bincount(flat_ids, minlength=num_experts).tolist()
        tok_idx = order // top_k
        gathered = h_tok.index_select(0, tok_idx).bfloat16()
        y_sorted = batched_experts(gathered, flat_ids[order], counts, w13_h, w2_h, _swiglu7_interleaved_torch, swiglu7_interleaved)
        if reference_precision:
            # Match the reference FP32 reduction in expert order, before the BF16 cast.
            weights = h_w.flatten().index_select(0, order)
            out[h].index_add_(0, tok_idx, y_sorted.float() * weights[:, None])
            continue
        y_orig = torch.empty_like(y_sorted)
        y_orig[order] = y_sorted
        y_orig = y_orig.view(num_tokens, top_k, head_dim).float() * h_w.unsqueeze(-1)
        out[h] = y_orig.sum(dim=1)
    return out.transpose(0, 1).to(tokens.dtype)


@lru_cache(maxsize=1)
def _warn_flash_fallback():
    from lightx2v.utils.parallel import is_main_process

    if is_main_process():
        logger.warning("[magi2] Hygon FlashAttention with FP32 LSE is unavailable. Using PyTorch reference attention.")


def _flash_with_sinks(q, k, v, sinks, used_tokens, softmax_scale, query_start):
    # In KV mode the whole sequence is visible to each host, but only its
    # local queries are evaluated. Trim their padding independently.
    total, heads, dim = q.shape
    used_kv = used_tokens if 0 < used_tokens <= k.shape[0] else k.shape[0]
    used = min(total, used_kv - query_start)
    if used <= 0:
        return torch.zeros_like(q)
    result = PLATFORM_ATTN_WEIGHT_REGISTER["flash_attn_hygon_dcu"].apply_with_lse(q[:used], k[:used_kv], v[:used_kv], softmax_scale)
    if result is None:
        from lightx2v.models.networks.magi2.kernels import _reference_attention_with_sinks

        _warn_flash_fallback()
        return _reference_attention_with_sinks(q, k, v, sinks, used, used_kv, softmax_scale)
    out, lse = result
    del result
    out = out.view(used, heads, dim)
    if sinks is not None:
        scale = torch.sigmoid(lse.float() - sinks.float().unsqueeze(0)).unsqueeze(-1)
        out = (out.float() * scale).to(q.dtype)
    if used == total:
        return out
    padded = torch.zeros_like(q)
    padded[:used] = out
    return padded


@torch.library.custom_op("lightx2v::magi2_hygon_attention", mutates_args=())
def hygon_attention(
    qkv: torch.Tensor,
    gate: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope: torch.Tensor,
    modality_ids: torch.Tensor,
    sinks_local: torch.Tensor,
    used_tokens: int,
    num_modality: int,
    num_q: int,
    num_kv: int,
    head_dim: int,
    eps: float,
    softmax_scale: float,
    sp_group_key: int,
    seq_p_quant_scheme: str | None = None,
) -> torch.Tensor:
    from lightx2v.models.networks.magi2.kernels import _fused_qknorm_rope_sp_prep, _fused_sp_out_gate, _get_process_group

    sp_group = _get_process_group(sp_group_key)
    sinks_arg = sinks_local if sinks_local.numel() > 0 else None
    exchange = _exchanges.get(sp_group_key)
    kv_exchange = exchange if exchange is not None and exchange.mode == "kv" else None
    if kv_exchange is not None:
        # Keep Q and the attention output on their originating host. Both SP8
        # subgroups own the same eight query heads per lane, sharing one KV head.
        sp_group = kv_exchange.node
        exchange = None
    if sinks_arg is not None and sp_group is not None:
        local_q = num_q // dist.get_world_size(sp_group)
        if sinks_arg.numel() == num_q:
            start = dist.get_rank(sp_group) * local_q
            sinks_arg = sinks_arg.reshape(-1).narrow(0, start, local_q)
        elif sinks_arg.numel() != local_q:
            raise ValueError("MAGI-2 attention needs the sinks for its assigned query heads")
    q, k, v = _fused_qknorm_rope_sp_prep(qkv, q_norm_w, k_norm_w, rope, modality_ids, num_modality, num_q, num_kv, head_dim, eps, sp_group, seq_p_quant_scheme, exchange)
    query_start = 0
    if kv_exchange is not None:
        k, v = kv_exchange.gather_kv(k, v)
        query_start = kv_exchange.host * q.shape[0]
    out = _flash_with_sinks(q, k, v, sinks_arg, used_tokens, softmax_scale, query_start)
    del q, k, v
    return _fused_sp_out_gate(out, gate, sp_group, seq_p_quant_scheme, exchange)


@hygon_attention.register_fake
def _hygon_attention_fake(
    qkv, gate, q_norm_w, k_norm_w, rope, modality_ids, sinks_local, used_tokens, num_modality, num_q, num_kv, head_dim, eps, softmax_scale, sp_group_key, seq_p_quant_scheme=None
):
    return qkv.new_empty((qkv.shape[0], num_q * head_dim))
