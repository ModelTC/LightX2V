# SPDX-License-Identifier: Apache-2.0
"""Ascend attention and expert execution for the shared MAGI-2 block loop."""

import torch.distributed as dist

from lightx2v.models.networks.magi2.infer.offload.transformer_infer import Magi2OffloadTransformerInfer
from lightx2v.models.networks.magi2.infer.pre_infer import Magi2PreInfer
from lightx2v.models.networks.magi2.infer.transformer_infer import Magi2TransformerInfer
from lightx2v.models.networks.magi2.kernels import cached_modality_runs
from lightx2v.models.networks.magi2.weights.common import apply_modality_rms_norm

from ._stage_timer import stage_timer
from .kernels import rainfusion_attention
from .mindie_fused_mhmoe import (
    MINDIE_FUSED_BF16_MOE_BACKEND,
    MINDIE_FUSED_MOE_BACKEND,
    MINDIE_FUSED_W4A4_MOE_BACKEND,
    MINDIE_FUSED_W8A8_MOE_BACKEND,
    begin_mhmoe_step,
    clear_mindie_caches,
    fused_mhmoe_forward,
)

_MOE_PRECISION = {
    MINDIE_FUSED_MOE_BACKEND: "mixed",
    MINDIE_FUSED_BF16_MOE_BACKEND: "bf16",
    MINDIE_FUSED_W8A8_MOE_BACKEND: "w8a8",
    MINDIE_FUSED_W4A4_MOE_BACKEND: "w4a4",
}


class AscendPreInfer(Magi2PreInfer):
    @stage_timer("pre_infer")
    def infer(self, weights, *, seq, **kwargs):
        out = super().infer(weights, seq=seq, **kwargs)
        if self.config.get("attn_type") == "rainfusion":
            # The shared block loop forwards sparse attention metadata unchanged.
            # RainFusion needs the request's video grid in place of Sage's block mask.
            out.sparse_blocks = seq.grid
        return out


def _modality_group_sizes(modality_ids):
    """MindIE shared experts consume contiguous video, audio and text runs."""
    counts = [0, 0, 0]
    runs = cached_modality_runs(modality_ids)
    previous = -1
    for _, count, modality in runs:
        if not previous < modality < len(counts):
            raise ValueError(f"MindIE requires contiguous groups in video, audio, text order, got {runs}")
        counts[modality] = count
        previous = modality
    return tuple(counts)


class _AscendBlocks:
    def __init__(self, config, arch, *, sp_group=None, ep_group=None):
        super().__init__(config, arch, sp_group=sp_group, ep_group=ep_group)
        self.ep_rank = 0 if ep_group is None else dist.get_rank(ep_group)
        self._mindie_precision = _MOE_PRECISION.get(config.get("magi2_moe_backend"))

    def _block_args(self, pre):
        if self._mindie_precision is not None:
            begin_mhmoe_step()
        return super()._block_args(pre)

    def close(self):
        super().close()
        if self._mindie_precision is not None:
            clear_mindie_caches()

    @stage_timer("attn_block")
    def _infer_attention(self, attn_w, x, rope, modality_ids, used_tokens, sparse_blocks=None):
        if self.attn_type != "rainfusion":
            return super()._infer_attention(attn_w, x, rope, modality_ids, used_tokens, sparse_blocks)
        sinks = attn_w.sinks.tensor
        if sinks.ndim == 2:
            sinks = sinks.squeeze(0)
        out = rainfusion_attention(
            attn_w.linear_qkv.apply(x, modality_ids),
            attn_w.linear_g.apply(x, modality_ids),
            attn_w.q_norm.weight,
            attn_w.k_norm.weight,
            rope,
            modality_ids,
            sinks[..., self._sink_start : self._sink_end].contiguous(),
            used_tokens,
            attn_w.num_modality,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            attn_w.q_norm.eps,
            self.softmax_scale,
            self.sp_group_key,
            self.seq_p_quant_scheme,
            sparse_blocks,
            self.config["rainfusion_attn_setting"],
        )
        return attn_w.linear_proj.apply(out, modality_ids)

    @stage_timer("moe")
    def _infer_moe_mlp(self, mlp_w, x, modality_ids, *, pre_normed=False):
        if self._mindie_precision is None:
            return super()._infer_moe_mlp(mlp_w, x, modality_ids, pre_normed=pre_normed)
        if not pre_normed:
            x = apply_modality_rms_norm(x, mlp_w.pre_norm.weight, num_modality=mlp_w.num_modality, modality_ids=modality_ids, eps=mlp_w.pre_norm.eps)
        arch = self.arch
        moe = mlp_w.mindie
        router = mlp_w.mindie_router
        bf16 = self._mindie_precision == "bf16"
        return fused_mhmoe_forward(
            x.contiguous(),
            split_weight=mlp_w.split_linear._get_actual_weight().t().contiguous(),
            merge_weight=mlp_w.merge_linear._get_actual_weight().t().contiguous(),
            router_weight=router.router_gate.tensor,
            expert_bias=router.router_expert_bias.tensor,
            w_gate=moe.w_gate_weight.tensor,
            w_up=moe.w_up_weight.tensor,
            w_down=moe.w_down_weight.tensor,
            w_shared_fc1=moe.w_shared_fc1.tensor,
            w_shared_fc2=moe.w_shared_fc2.tensor,
            w_gate_scale=None if bf16 else moe.w_gate_weight_scale.tensor,
            w_up_scale=None if bf16 else moe.w_up_weight_scale.tensor,
            w_down_scale=None if bf16 else moe.w_down_weight_scale.tensor,
            w_shared_fc1_scale=None if bf16 else moe.w_shared_fc1_scale.tensor,
            w_shared_fc2_scale=None if bf16 else moe.w_shared_fc2_scale.tensor,
            num_heads=arch.moe_num_heads,
            head_dim=arch.split_merge_dim // arch.moe_num_heads,
            num_experts=arch.moe_num_experts,
            top_k=arch.moe_top_k,
            intermediate_size=arch.moe_expert_intermediate_size,
            hidden_size=arch.hidden_size,
            route_scale=arch.moe_route_scale,
            route_norm=arch.moe_route_norm,
            score_func=arch.moe_score_func,
            modality_group_sizes=_modality_group_sizes(modality_ids),
            ep_group_key=self.ep_group_key,
            ep_world_size=self.ep_size,
            ep_rank=self.ep_rank,
            layer_idx=mlp_w.layer_idx,
            moe_precision=self._mindie_precision,
        )


class AscendTransformerInfer(_AscendBlocks, Magi2TransformerInfer):
    pass


class AscendOffloadTransformerInfer(_AscendBlocks, Magi2OffloadTransformerInfer):
    pass
