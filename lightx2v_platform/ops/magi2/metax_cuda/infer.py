# SPDX-License-Identifier: Apache-2.0
"""Bind the C500 attention mesh, EP exchange and local expert implementation."""

from lightx2v.models.networks.magi2.infer.offload.transformer_infer import Magi2OffloadTransformerInfer
from lightx2v.models.networks.magi2.infer.transformer_infer import Magi2TransformerInfer
from lightx2v.models.networks.magi2.kernels import register_process_group

from .attention import get_magi2_metax_flash_attn2, metax_attention
from .kernels import register_mesh_exchange, use_mctlass


class _MetaXBlocks:
    def __init__(self, config, arch, *, sp_group=None, ep_group=None):
        super().__init__(config, arch, sp_group=sp_group, ep_group=ep_group)
        self._use_mctlass = config.get("moe_backend") == "metax_mctlass_moe"
        mesh = config.get("magi2_attn_mesh")
        if (config.get("parallel") or {}).get("ep_use_attn_mesh"):
            self.ep_group_key = register_mesh_exchange(mesh, ep_group)
        if self.attn_type == "metax_flash_attn2":
            get_magi2_metax_flash_attn2()
            self.kv_group_key = 0
            if self.sp_size > self.num_kv_heads:
                if mesh is None:
                    raise ValueError("MAGI-2 needs the paired KV attention mesh when SP exceeds the number of KV heads")
                self.sp_group_key = register_process_group(mesh.get_group("ulysses"))
                self.kv_group_key = register_process_group(mesh.get_group("kv"))
                local_q = self.num_heads // mesh.size(1)
                self._sink_start = mesh.get_local_rank("ulysses") * local_q
                self._sink_end = self._sink_start + local_q

    def infer(self, block_weights, pre_infer_out):
        # Scope the choice to this model invocation, outside compiled blocks.
        token = use_mctlass.set(self._use_mctlass)
        try:
            return super().infer(block_weights, pre_infer_out)
        finally:
            use_mctlass.reset(token)

    def _infer_attention(self, attn_w, x, rope, modality_ids, used_tokens, sparse_blocks=None):
        if self.attn_type != "metax_flash_attn2":
            return super()._infer_attention(attn_w, x, rope, modality_ids, used_tokens, sparse_blocks)
        sinks = attn_w.sinks.tensor.reshape(-1)
        out = metax_attention(
            attn_w.linear_qkv.apply(x, modality_ids),
            attn_w.linear_g.apply(x, modality_ids),
            attn_w.q_norm.weight,
            attn_w.k_norm.weight,
            rope,
            modality_ids,
            sinks[self._sink_start : self._sink_end].contiguous(),
            used_tokens,
            attn_w.num_modality,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            attn_w.q_norm.eps,
            self.softmax_scale,
            self.sp_group_key,
            self.kv_group_key,
        )
        return attn_w.linear_proj.apply(out, modality_ids)


class MetaXTransformerInfer(_MetaXBlocks, Magi2TransformerInfer):
    pass


class MetaXOffloadTransformerInfer(_MetaXBlocks, Magi2OffloadTransformerInfer):
    pass
