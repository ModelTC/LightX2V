# SPDX-License-Identifier: Apache-2.0
"""Cambricon implementations of the standard MAGI-2 attention and expert kernels."""

from contextvars import ContextVar
from functools import lru_cache

import torch

from lightx2v_platform.registry_factory import PLATFORM_ATTN_WEIGHT_REGISTER

# The torch mHC fallback splits a single tensor. Custom op outputs must not alias.
clone_mhc_views = True

# None denotes the standard interleaved checkpoint layout. The MLU grouped GEMM
# uses the original Gate/Up halves and a model-specific temporary memory limit.
stacked_moe_chunk_size = ContextVar("magi2_mlu_moe_chunk_size", default=None)


@lru_cache(maxsize=1)
def _flash_attention():
    return PLATFORM_ATTN_WEIGHT_REGISTER["mlu_flash_attn"]()


def flash_with_sinks(q, k, v, sinks_local, used_tokens, softmax_scale):
    total = q.size(0)
    used = used_tokens if 0 < used_tokens <= total else total
    if not used:
        return torch.zeros_like(q)
    out, lse = _flash_attention().apply_with_lse(q[:used], k[:used], v[:used], softmax_scale=softmax_scale)
    out = out.view_as(q[:used])
    if sinks_local is not None:
        scale = torch.sigmoid(lse.float() - sinks_local.float().unsqueeze(0))
        out = (out.float() * scale.unsqueeze(-1)).to(q.dtype)
    if used < total:
        padded = torch.zeros_like(q)
        padded[:used] = out
        return padded
    return out


def get_gate_bf16x3(gate_fp32: torch.Tensor) -> torch.Tensor:
    # MLU routing consumes the original FP32 gate.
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
    from lightx2v.models.networks.magi2.kernels import _mh_moe_torch_fallback, _route_tokens_torch

    if w13_scale is not None or w2_scale is not None or w13.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        raise ValueError("MAGI-2 on MLU requires unquantized BF16 experts")
    chunk_size = stacked_moe_chunk_size.get()
    if chunk_size is None:
        return _mh_moe_torch_fallback(tokens, gate_fp32, expert_bias, w13, w2, top_k, route_scale, route_norm, score_func, num_heads, num_experts)

    from lightx2v_platform.ops.moe.cambricon_mlu.grouped_moe import grouped_moe

    ids, probs = _route_tokens_torch(tokens, gate_fp32, expert_bias, top_k, route_scale, route_norm, score_func, num_heads, num_experts, reference_precision)
    return grouped_moe(tokens, ids, probs, w13, w2, chunk_size)
