# SPDX-License-Identifier: Apache-2.0
"""Bind the BW1000 transport and attention at transformer construction."""

from lightx2v.models.networks.magi2.infer.offload.transformer_infer import Magi2OffloadTransformerInfer
from lightx2v.models.networks.magi2.infer.transformer_infer import Magi2TransformerInfer

from .kernels import hygon_attention, register_exchange


class _HygonBlocks:
    def __init__(self, config, arch, *, sp_group=None, ep_group=None):
        super().__init__(config, arch, sp_group=sp_group, ep_group=ep_group)
        mode = (config.get("parallel") or {}).get("hygon_all_to_all", "flat")
        if mode != "flat":
            if sp_group is None or sp_group is not ep_group:
                raise ValueError("Hierarchical exchange requires a shared SP/EP group")
            self.sp_group_key = self.ep_group_key = register_exchange(sp_group, mode)

    def _infer_attention(self, attn_w, x, rope, modality_ids, used_tokens, sparse_blocks=None):
        if self.attn_type != "flash_attn_hygon_dcu":
            return super()._infer_attention(attn_w, x, rope, modality_ids, used_tokens, sparse_blocks)
        # The exchange owns head placement. KV mode uses host-local SP ranks.
        out = hygon_attention(
            attn_w.linear_qkv.apply(x, modality_ids),
            attn_w.linear_g.apply(x, modality_ids),
            attn_w.q_norm.weight,
            attn_w.k_norm.weight,
            rope,
            modality_ids,
            attn_w.sinks.tensor.reshape(-1),
            used_tokens,
            attn_w.num_modality,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            attn_w.q_norm.eps,
            self.softmax_scale,
            self.sp_group_key,
            self.seq_p_quant_scheme,
        )
        return attn_w.linear_proj.apply(out, modality_ids)


class HygonTransformerInfer(_HygonBlocks, Magi2TransformerInfer):
    pass


class HygonOffloadTransformerInfer(_HygonBlocks, Magi2OffloadTransformerInfer):
    pass
