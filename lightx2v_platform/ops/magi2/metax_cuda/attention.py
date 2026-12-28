# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 FlashAttention 2 with paired KV groups on MetaX C500."""

from __future__ import annotations

from functools import lru_cache

import torch
import torch.distributed as dist


@lru_cache(maxsize=1)
def get_magi2_metax_flash_attn2():
    from lightx2v_platform.registry_factory import PLATFORM_ATTN_WEIGHT_REGISTER

    if "metax_flash_attn2" not in PLATFORM_ATTN_WEIGHT_REGISTER:
        raise RuntimeError("MAGI-2 metax_flash_attn2 requires PLATFORM=metax_cuda")
    return PLATFORM_ATTN_WEIGHT_REGISTER["metax_flash_attn2"]()


def _run_metax_fa2_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks_local: torch.Tensor | None,
    used_tokens: int,
    softmax_scale: float,
    kv_group: dist.ProcessGroup | None,
) -> torch.Tensor:
    rows, heads, dim = q.shape
    start = 0
    if kv_group is not None:
        from lightx2v.models.networks.magi2.kernels import _get_staging_buffer

        # Both Ulysses rows must exchange KV even if one row has only padding.
        start = dist.get_rank(kv_group) * rows
        packed = torch.stack((k, v), dim=1)
        # The collective writes this cached buffer across calls with different inference modes.
        with torch.inference_mode(False):
            full = _get_staging_buffer(("attn_kv", id(kv_group)), (2 * rows, *packed.shape[1:]), k.dtype, k.device)
        dist.all_gather_into_tensor(full, packed, group=kv_group)
        k, v = full.unbind(dim=1)
        del packed

    used_kv = used_tokens if 0 < used_tokens <= k.shape[0] else k.shape[0]
    used_q = min(rows, used_kv - start)
    if used_q <= 0:
        return torch.zeros_like(q)

    out, lse = get_magi2_metax_flash_attn2().apply_with_lse(q[:used_q], k[:used_kv], v[:used_kv], softmax_scale=softmax_scale)
    out = out.view(used_q, heads, dim)
    if sinks_local is not None:
        scale = torch.sigmoid(lse.float() - sinks_local.float())
        out = (out.float() * scale.unsqueeze(-1)).to(q.dtype)
    if used_q == rows:
        return out
    result = torch.empty_like(q)
    result[:used_q].copy_(out)
    result[used_q:].zero_()
    return result


@torch.library.custom_op("lightx2v::magi2_metax_attention", mutates_args=())
def metax_attention(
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
    kv_group_key: int,
) -> torch.Tensor:
    from lightx2v.models.networks.magi2.kernels import _fused_qknorm_rope_sp_prep, _fused_sp_out_gate, _get_process_group

    sp_group = _get_process_group(sp_group_key)
    kv_group = _get_process_group(kv_group_key)
    sinks = sinks_local if sinks_local.numel() else None
    q, k, v = _fused_qknorm_rope_sp_prep(qkv, q_norm_w, k_norm_w, rope, modality_ids, num_modality, num_q, num_kv, head_dim, eps, sp_group)
    out = _run_metax_fa2_with_sinks(q, k, v, sinks, used_tokens, softmax_scale, kv_group)
    del q, k, v
    return _fused_sp_out_gate(out, gate, sp_group)


@metax_attention.register_fake
def _metax_attention_fake(qkv, gate, q_norm_w, k_norm_w, rope, modality_ids, sinks_local, used_tokens, num_modality, num_q, num_kv, head_dim, eps, softmax_scale, sp_group_key, kv_group_key):
    return qkv.new_empty((qkv.shape[0], num_q * head_dim))
