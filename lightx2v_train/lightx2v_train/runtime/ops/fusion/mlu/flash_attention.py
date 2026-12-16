"""Cambricon BANG FlashAttention with the training attention contract."""

from functools import lru_cache

import torch
from loguru import logger

from lightx2v_train.runtime.ops.attention import sdpa_attention


@lru_cache(maxsize=16)
def _log_dispatch(query_length, key_length, heads, head_dim):
    logger.info("[train] Wan MLU flash_attention active q={} kv={} heads={} head_dim={}", query_length, key_length, heads, head_dim)


def bang_flash_attention(q, k, v, *, mask, dropout_p, softmax_scale, dtype):
    if q.device.type != "mlu" or mask is not None or q.ndim != 4 or v.dtype not in (torch.float16, torch.bfloat16) or q.size(-1) != v.size(-1) or not 8 <= q.size(-1) <= 256 or q.size(-1) % 8:
        return sdpa_attention(q, k, v, mask=mask, dropout_p=dropout_p, softmax_scale=softmax_scale, dtype=dtype)

    from flash_attn import flash_attn_func

    _log_dispatch(q.size(1), k.size(1), q.size(2), q.size(3))
    return flash_attn_func(
        q.to(v.dtype),
        k.to(v.dtype),
        v,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=False,
        deterministic=torch.are_deterministic_algorithms_enabled(),
    ).to(v.dtype)
