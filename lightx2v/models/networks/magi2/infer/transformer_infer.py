# SPDX-License-Identifier: Apache-2.0
"""LightX2V BaseTransformerInfer implementations for official MAGI-2, Preview, and Refiner."""

from __future__ import annotations

import math
from functools import partial

import torch
import torch.distributed as dist
from loguru import logger

from lightx2v.common.transformer_infer.transformer_infer import BaseTransformerInfer
from lightx2v.models.networks.magi2.arch_config import (
    Magi2ArchConfig,
    Magi2PreviewArchConfig,
    Magi2RefinerArchConfig,
)
from lightx2v.models.networks.magi2.infer.module_io import (
    Magi2PreInferOut,
    Magi2PreviewPreInferOut,
    Magi2RefinerPreInferOut,
)
from lightx2v.models.networks.magi2.kernels import (
    get_gate_bf16x3,
    get_magi2_sage_attn2,
    get_magi2_sage_attn2_sparse,
    magi2_ep_moe_overlapped_op,
    magi2_ffa_block_attn_qkv_op,
    magi2_fp8_split_op,
    magi2_mh_moe_ranked_op,
    magi2_mhc_pre_norm_fused_op,
    magi2_mhc_sinkhorn_mix_output_op,
    magi2_sink_attn_qkv_op,
    magi2_v2_mhc_pre_norm_fused_op,
    magi2_v2_mhc_sinkhorn_mix_output_op,
    mix_residual_streams,
    register_process_group,
    split_modality_ids,
    swiglu7_interleaved,
)
from lightx2v.models.networks.magi2.weights.common import (
    Magi2DenseMLPWeights,
    Magi2MoEMLPWeights,
    apply_modality_rms_norm,
)
from lightx2v.models.networks.magi2.weights.transformer_weights import (
    Magi2BlockWeights,
    Magi2OfficialAttentionWeights,
    Magi2PreviewAttentionWeights,
    Magi2PreviewBlockWeights,
    Magi2PreviewTransformerWeights,
    Magi2RefinerAttentionWeights,
    Magi2RefinerBlockWeights,
    Magi2RefinerTransformerWeights,
    Magi2TransformerWeights,
)
from lightx2v_platform.base.global_var import PLATFORM


def _is_plain_bf16_mm(mm_w) -> bool:
    return not getattr(mm_w, "has_lora_branch", False) and hasattr(mm_w, "weight") and mm_w.weight is not None and mm_w.weight.dtype == torch.bfloat16


class _Magi2BaseTransformerInfer(BaseTransformerInfer):
    """Shared family-level torch.compile and Dense/MoE MLP execution for MAGI-2 DiTs."""

    def __init__(
        self,
        config: dict,
        arch: Magi2ArchConfig | Magi2PreviewArchConfig | Magi2RefinerArchConfig,
        *,
        sp_group: dist.ProcessGroup | None = None,
        ep_group: dist.ProcessGroup | None = None,
    ) -> None:
        self.config = config
        self.arch = arch
        self.sp_group = sp_group
        self.ep_group = ep_group
        self.sp_group_key = register_process_group(sp_group)
        self.ep_group_key = register_process_group(ep_group)
        self.sp_size = 1 if sp_group is None else dist.get_world_size(sp_group)
        self.sp_rank = 0 if sp_group is None else dist.get_rank(sp_group)
        self.ep_size = 1 if ep_group is None else dist.get_world_size(ep_group)
        self.overlap_ep = bool((config.get("parallel") or {}).get("overlap_ep", True))
        self.ep_chunk_size = (config.get("parallel") or {}).get("ep_chunk_size")
        self.ep_quant_scheme = (config.get("parallel") or {}).get("ep_quant_scheme")
        self.fp8_qmax = config.get("dit_fp8_activation_qmax")
        self.share_moe_input_quant = config.get("share_moe_input_quant", False)
        # Other architectures may use different GEMMs for fused and standalone FP8.
        self.share_triton_fp8 = (
            self.share_moe_input_quant
            and config.get("dit_quant_scheme") == "fp8-triton"
            and self.fp8_qmax is None
            and not config.get("do_mm_calib", False)
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability() == (9, 0)
        )
        self.mm_indices = frozenset(arch.mm_layers)
        self.head_dim = arch.head_dim
        self.num_heads = arch.num_attention_heads
        self.num_kv_heads = arch.num_query_groups
        self.softmax_scale = self.head_dim**-0.5
        local_q = self.num_heads // self.sp_size
        self._sink_start = self.sp_rank * local_q
        self._sink_end = self._sink_start + local_q

        self.infer_func = self.infer_without_offload
        self.init_compile(config)

    def get_compile_block_key(self, block_idx: int, block) -> str:
        """Share one compiled graph per homogeneous block family ('mm' dense vs 'main' MoE/single-modality)."""
        del block
        return "mm" if block_idx in self.mm_indices else "main"

    def _infer_mm_block(self, block, *args):
        return self.infer_block(block, *args)

    def _infer_main_block(self, block, *args):
        return self.infer_block(block, *args)

    def get_compiled_block(self, block_idx: int, block):
        family = self.get_compile_block_key(block_idx, block)
        compiled = self.compiled_blocks.get(family)
        if compiled is None:
            # Distinct methods give MM and Main separate Python code objects so Dynamo never shares guards across families.
            target = self._infer_mm_block if family == "mm" else self._infer_main_block
            compiled = self._compile_block_fn(target, fullgraph=self.config.get("magi2_fullgraph", False))
            self.compiled_blocks[family] = compiled
        return partial(compiled, block)

    def init_offload_managers(self, block_weights, device) -> None:
        del block_weights, device

    def close(self) -> None:
        self.compiled_blocks.clear()

    def _infer_dense_mlp(
        self,
        mlp_w: Magi2DenseMLPWeights,
        x: torch.Tensor,
        modality_ids: torch.Tensor,
        *,
        pre_normed: bool = False,
    ) -> torch.Tensor:
        h = x if pre_normed else apply_modality_rms_norm(x, mlp_w.pre_norm.weight, num_modality=mlp_w.num_modality, modality_ids=modality_ids, eps=mlp_w.pre_norm.eps)
        h = swiglu7_interleaved(mlp_w.up_gate_proj.apply(h, modality_ids))
        return mlp_w.down_proj.apply(h, modality_ids)

    def _infer_moe_mlp(
        self,
        mlp_w: Magi2MoEMLPWeights,
        x: torch.Tensor,
        modality_ids: torch.Tensor,
        *,
        pre_normed: bool = False,
    ) -> torch.Tensor:
        h = x if pre_normed else apply_modality_rms_norm(x, mlp_w.pre_norm.weight, num_modality=mlp_w.num_modality, modality_ids=modality_ids, eps=mlp_w.pre_norm.eps)
        arch = self.arch
        moe = mlp_w.moe_mlp
        local_num_heads = arch.moe_num_heads // self.ep_size

        # Keep expert dispatch, independent shared projections and combine in one compiled op.
        if (
            moe.fp8
            and not any(
                mm.has_lora_branch
                for mm in (
                    mlp_w.merge_linear,
                    mlp_w.shared_expert_fc1,
                    mlp_w.shared_expert_fc2,
                    *mlp_w.modality_specific_shared_expert_fc1.linears,
                    *mlp_w.modality_specific_shared_expert_fc2.linears,
                )
            )
        ) or (
            _is_plain_bf16_mm(mlp_w.merge_linear)
            and _is_plain_bf16_mm(mlp_w.shared_expert_fc1)
            and _is_plain_bf16_mm(mlp_w.shared_expert_fc2)
            and mlp_w.modality_specific_shared_expert_fc1.is_plain_bf16
            and mlp_w.modality_specific_shared_expert_fc2.is_plain_bf16
        ):
            split = mlp_w.split_linear
            xq = xs = None
            if self.share_moe_input_quant and getattr(split, "fp8_activation_qmax", None) and split.fp8_accum_dtype == torch.float16 and not split.has_lora_branch:
                moe_in, xq, xs = magi2_fp8_split_op(h, split.weight, split.weight_scale, split._get_actual_bias(), split.fp8_activation_qmax)
            elif self.share_triton_fp8 and moe.fp8 and not split.has_lora_branch and split.infer_dtype == h.dtype:
                moe_in, xq, xs = magi2_fp8_split_op(h, split.weight, split.weight_scale, split._get_actual_bias(), None)
            else:
                moe_in = split.apply(h)
            return magi2_ep_moe_overlapped_op(
                h,
                moe_in,
                modality_ids,
                moe.router_gate.tensor,
                moe.router_expert_bias.tensor,
                moe.experts_w13.tensor,
                moe.experts_w2.tensor,
                mlp_w.merge_linear._get_actual_weight(),
                mlp_w.shared_expert_fc1._get_actual_weight(),
                mlp_w.shared_expert_fc2._get_actual_weight(),
                mlp_w.modality_specific_shared_expert_fc1.actual_weights,
                mlp_w.modality_specific_shared_expert_fc2.actual_weights,
                arch.moe_num_heads,
                local_num_heads,
                arch.moe_num_experts,
                arch.moe_top_k,
                arch.moe_route_scale,
                arch.moe_route_norm,
                arch.moe_score_func,
                self.ep_group_key,
                self.overlap_ep,
                mlp_w.modality_specific_shared_expert_fc1.fp8_scales if moe.fp8 else [],
                mlp_w.modality_specific_shared_expert_fc2.fp8_scales if moe.fp8 else [],
                moe.w13_scale.tensor if moe.fp8 else None,
                moe.w2_scale.tensor if moe.fp8 else None,
                mlp_w.merge_linear.weight_scale if moe.fp8 else None,
                mlp_w.shared_expert_fc1.weight_scale if moe.fp8 else None,
                mlp_w.shared_expert_fc2.weight_scale if moe.fp8 else None,
                self.fp8_qmax,
                self.ep_quant_scheme,
                xq,
                xs,
                self.ep_chunk_size,
            )

        # Quantized / LoRA MMWeight path (uses native MMWeight.apply with EP all-to-all overlap).
        moe_in = mlp_w.split_linear.apply(h)
        num_tokens = h.shape[0]
        moe_hidden = moe_in.shape[1]
        head_dim = moe_hidden // arch.moe_num_heads
        gate_fp32 = moe.router_gate.tensor
        gate3 = get_gate_bf16x3(gate_fp32)

        if self.ep_size == 1:
            owned = moe_in.view(num_tokens, local_num_heads, head_dim)
            routed = magi2_mh_moe_ranked_op(
                owned,
                gate3,
                gate_fp32,
                moe.router_expert_bias.tensor,
                moe.experts_w13.tensor,
                moe.experts_w2.tensor,
                arch.moe_top_k,
                arch.moe_route_scale,
                arch.moe_route_norm,
                arch.moe_score_func,
                local_num_heads,
                arch.moe_num_experts,
                moe.w13_scale.tensor if moe.fp8 else None,
                moe.w2_scale.tensor if moe.fp8 else None,
                self.fp8_qmax,
            ).reshape(num_tokens, moe_hidden)
            routed = mlp_w.merge_linear.apply(routed)
            agnostic = mlp_w.shared_expert_fc2.apply(swiglu7_interleaved(mlp_w.shared_expert_fc1.apply(h)))
            per_mod = mlp_w.modality_specific_shared_expert_fc2.apply(
                swiglu7_interleaved(mlp_w.modality_specific_shared_expert_fc1.apply(h, modality_ids)),
                modality_ids,
            )
            return routed + agnostic + per_mod

        send_disp = moe_in.view(num_tokens, self.ep_size, local_num_heads, head_dim).transpose(0, 1).contiguous()
        recv_disp = torch.empty_like(send_disp)
        if self.overlap_ep:
            work = dist.all_to_all_single(recv_disp, send_disp, group=self.ep_group, async_op=True)
            agnostic = mlp_w.shared_expert_fc2.apply(swiglu7_interleaved(mlp_w.shared_expert_fc1.apply(h)))
            work.wait()
        else:
            dist.all_to_all_single(recv_disp, send_disp, group=self.ep_group)
            agnostic = mlp_w.shared_expert_fc2.apply(swiglu7_interleaved(mlp_w.shared_expert_fc1.apply(h)))

        owned = recv_disp.reshape(self.ep_size * num_tokens, local_num_heads, head_dim)
        moe_out = magi2_mh_moe_ranked_op(
            owned,
            gate3,
            gate_fp32,
            moe.router_expert_bias.tensor,
            moe.experts_w13.tensor,
            moe.experts_w2.tensor,
            arch.moe_top_k,
            arch.moe_route_scale,
            arch.moe_route_norm,
            arch.moe_score_func,
            local_num_heads,
            arch.moe_num_experts,
            moe.w13_scale.tensor if moe.fp8 else None,
            moe.w2_scale.tensor if moe.fp8 else None,
            self.fp8_qmax,
        )
        send_undisp = moe_out.view(self.ep_size, num_tokens, local_num_heads, head_dim).contiguous()
        recv_undisp = torch.empty_like(send_undisp)
        if self.overlap_ep:
            work = dist.all_to_all_single(recv_undisp, send_undisp, group=self.ep_group, async_op=True)
            per_mod = mlp_w.modality_specific_shared_expert_fc2.apply(
                swiglu7_interleaved(mlp_w.modality_specific_shared_expert_fc1.apply(h, modality_ids)),
                modality_ids,
            )
            work.wait()
        else:
            dist.all_to_all_single(recv_undisp, send_undisp, group=self.ep_group)
            per_mod = mlp_w.modality_specific_shared_expert_fc2.apply(
                swiglu7_interleaved(mlp_w.modality_specific_shared_expert_fc1.apply(h, modality_ids)),
                modality_ids,
            )
        routed_full = recv_undisp.transpose(0, 1).contiguous().view(num_tokens, moe_hidden)
        return mlp_w.merge_linear.apply(routed_full) + agnostic + per_mod

    def infer(self, block_weights, pre_infer_out):
        return self.infer_func(block_weights, pre_infer_out)


class Magi2TransformerInfer(_Magi2BaseTransformerInfer):
    """Official MAGI-2 transformer inference (4-stream v2 mHC + GQA with sinks + Dense/MoE MLP)."""

    if PLATFORM == "musa":

        def _infer_dense_mlp(self, mlp_w, x, modality_ids, *, pre_normed=False):
            down = mlp_w.down_proj
            if not down.fp8_mate or down.linears is None or any(mm.has_lora_branch for mm in down.linears):
                return super()._infer_dense_mlp(mlp_w, x, modality_ids, pre_normed=pre_normed)

            from lightx2v_platform.ops.magi2.mthreads_musa.kernels import _modality_fp8_blockwise_gemm_prequant, swiglu7_fp8_1x128

            h = x if pre_normed else apply_modality_rms_norm(x, mlp_w.pre_norm.weight, num_modality=mlp_w.num_modality, modality_ids=modality_ids, eps=mlp_w.pre_norm.eps)
            hq, hs = swiglu7_fp8_1x128(mlp_w.up_gate_proj.apply(h, modality_ids))
            return _modality_fp8_blockwise_gemm_prequant(hq, hs, down.actual_weights, down.fp8_scales, modality_ids, h.dtype)

    def __init__(
        self,
        config: dict,
        arch: Magi2ArchConfig,
        *,
        sp_group: dist.ProcessGroup | None = None,
        ep_group: dist.ProcessGroup | None = None,
    ) -> None:
        super().__init__(config, arch, sp_group=sp_group, ep_group=ep_group)
        self.sp_head_chunk = (config.get("parallel") or {}).get("sp_head_chunk", 0)
        divisors = config.get("nvfp4_attn_scale_divisors")
        self.scale_candidates = 127 if divisors is None else sum(1 << int(2 * (d - 4)) for d in divisors)
        self.seq_p_quant_scheme = (config.get("parallel") or {}).get("seq_p_quant_scheme")
        self.attn_type = config.get("attn_type", "flash_attn3")
        # Keep slot warmup and graph replay on the same implementation. Triton
        # backend negotiation and wave calibration require host synchronization.
        if self.attn_type == "sage_attn2_triton" and (config.get("magi2_slot_graph") or config.get("compile_options", {}).get("triton.cudagraphs")):
            if self.sp_rank == 0:
                logger.warning("[magi2] CUDA graph capture cannot negotiate sage_attn2_triton. Using sage_attn2 for warmup and replay.")
            self.attn_type = "sage_attn2"
        self.sage2_load_balance = config.get("sage2_load_balance", True)
        self.sage2_sparsity = config.get("sage2_sparsity", 0.8) if self.attn_type == "sage_attn2_sparse" else 0.8
        if self.attn_type in ("sage_attn2", "sage_attn2_triton"):
            get_magi2_sage_attn2()
        elif self.attn_type == "sage_attn2_sparse":
            # Fail locally before entering Ulysses collectives. No dense fallback or per-layer negotiation.
            if (
                self.sp_size != 8
                or not torch.cuda.is_available()
                or torch.cuda.get_device_capability() != (9, 0)
                or torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count != 132
            ):
                raise RuntimeError("MAGI-2 sage_attn2_sparse requires a 132-SM Hopper GPU and SP=8")
            get_magi2_sage_attn2_sparse()
            if self.sp_rank == 0:
                logger.info("[magi2] attention=sage_attn2_sparse, sage2_sparsity={}, sage2_load_balance=False", self.sage2_sparsity)
        if self.sp_rank == 0 and self.attn_type != "sage_attn2_sparse":
            logger.info("[magi2] attention={}", self.attn_type)
        self.mhc_sinkhorn_iters = arch.mhc_sinkhorn_iters
        self.mhc_eps = 1e-12
        self.mhc_rms_eps = 1e-6
        self._chunk_ids = None

    def _block_args(self, pre: Magi2PreInferOut) -> tuple:
        # Build views outside torch.compile so every layer receives the same
        # tensor keys, with modality runs derived from the CPU packing metadata.
        ids = pre.modality_ids
        chunk = self.config.get("token_chunk_size")
        views = None
        if chunk and len(ids) > chunk:
            if self._chunk_ids is not ids or self._chunk_size != chunk:
                self._chunk_ids = ids
                self._chunk_size = chunk
                self._chunk_views = split_modality_ids(ids, chunk)
            views = self._chunk_views
        return pre.rope, ids, pre.used_tokens, pre.sparse_blocks, views

    def _mix(self, streams, block_out, post, res):
        args = streams, block_out, post, res, self.mhc_sinkhorn_iters, self.mhc_eps
        if self.config.get("token_chunk_size") and not self.use_compile:
            return mix_residual_streams(*args, inplace=True)
        return magi2_v2_mhc_sinkhorn_mix_output_op(*args)

    def _infer_attention(
        self,
        attn_w: Magi2OfficialAttentionWeights,
        x: torch.Tensor,
        rope: torch.Tensor,
        modality_ids: torch.Tensor,
        used_tokens: int,
        sparse_blocks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qkv = attn_w.linear_qkv.apply(x, modality_ids)
        gate = attn_w.linear_g.apply(x, modality_ids)
        sinks_t = attn_w.sinks.tensor.squeeze(0) if attn_w.sinks.tensor.ndim == 2 and attn_w.sinks.tensor.shape[0] == 1 else attn_w.sinks.tensor
        sinks_local = sinks_t[..., self._sink_start : self._sink_end].contiguous()
        out = magi2_sink_attn_qkv_op(
            qkv,
            gate,
            attn_w.q_norm.weight,
            attn_w.k_norm.weight,
            rope,
            modality_ids,
            sinks_local,
            used_tokens,
            attn_w.num_modality,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            attn_w.q_norm.eps,
            self.softmax_scale,
            self.sp_group_key,
            self.attn_type,
            self.seq_p_quant_scheme,
            self.sp_head_chunk,
            self.scale_candidates,
            self.sage2_load_balance,
            self.sage2_sparsity,
            sparse_blocks,
        )
        return attn_w.linear_proj.apply(out, modality_ids)

    def infer_block(
        self,
        block: Magi2BlockWeights,
        streams: torch.Tensor,
        rope: torch.Tensor,
        modality_ids: torch.Tensor,
        used_tokens: int,
        sparse_blocks: torch.Tensor | None = None,
        modality_chunks: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        attn_in, h_post, h_res = magi2_v2_mhc_pre_norm_fused_op(
            streams,
            block.mhc_attn.proj.tensor,
            block.mhc_attn.bias.tensor,
            self.mhc_rms_eps,
            block.attention.pre_norm.weight,
            block.attention.pre_norm.eps,
            modality_ids,
            block.num_modality,
            block.attention.num_modality,
        )
        attn_out = self._infer_attention(block.attention, attn_in, rope, modality_ids, used_tokens, sparse_blocks)
        streams = self._mix(streams, attn_out, h_post, h_res)
        del attn_in, attn_out

        mlp_in, h_post, h_res = magi2_v2_mhc_pre_norm_fused_op(
            streams,
            block.mhc_mlp.proj.tensor,
            block.mhc_mlp.bias.tensor,
            self.mhc_rms_eps,
            block.mlp.pre_norm.weight,
            block.mlp.pre_norm.eps,
            modality_ids,
            block.num_modality,
            block.mlp.num_modality,
        )
        project = self._infer_moe_mlp if block.is_moe_layer else self._infer_dense_mlp
        if modality_chunks is not None:
            # Token-wise MLPs need no overlap. All SP ranks have the same padded length.
            for rows, ids in zip(mlp_in.split(self.config["token_chunk_size"]), modality_chunks):
                rows.copy_(project(block.mlp, rows, ids, pre_normed=True))
            mlp_out = mlp_in
        else:
            mlp_out = project(block.mlp, mlp_in, modality_ids, pre_normed=True)
        return self._mix(streams, mlp_out, h_post, h_res)

    @torch.no_grad()
    def infer_without_offload(self, block_weights: Magi2TransformerWeights, pre_infer_out: Magi2PreInferOut) -> torch.Tensor:
        streams = pre_infer_out.streams
        step_args = self._block_args(pre_infer_out)
        for block_idx, block in enumerate(block_weights.blocks):
            streams = self.run_block(block_idx, block, streams, *step_args)
        return streams


class Magi2PreviewTransformerInfer(_Magi2BaseTransformerInfer):
    """Legacy MAGI-2-preview Stage 1 transformer inference (4-stream v1 mHC + GQA FA3+Sink + Dense/MoE MLP)."""

    def __init__(
        self,
        config: dict,
        arch: Magi2PreviewArchConfig,
        *,
        sp_group: dist.ProcessGroup | None = None,
        ep_group: dist.ProcessGroup | None = None,
    ) -> None:
        super().__init__(config, arch, sp_group=sp_group, ep_group=ep_group)
        self.mhc_sinkhorn_iters = arch.mhc_sinkhorn_iters
        self.mhc_eps = 1e-12
        self.mhc_matmul_scale = 1.0 / math.sqrt(arch.num_stream * arch.hidden_size)

    def _infer_attention(
        self,
        attn_w: Magi2PreviewAttentionWeights,
        x: torch.Tensor,
        rope: torch.Tensor,
        modality_ids: torch.Tensor,
        used_tokens: int,
    ) -> torch.Tensor:
        qkv = attn_w.linear_qkv.apply(x, modality_ids)
        gate = attn_w.linear_g.apply(x, modality_ids)
        sinks_t = attn_w.sinks.tensor.squeeze(0) if attn_w.sinks.tensor.ndim == 2 and attn_w.sinks.tensor.shape[0] == 1 else attn_w.sinks.tensor
        sinks_local = sinks_t[..., self._sink_start : self._sink_end].contiguous()
        out = magi2_sink_attn_qkv_op(
            qkv,
            gate,
            attn_w.q_norm.weight,
            attn_w.k_norm.weight,
            rope,
            modality_ids,
            sinks_local,
            used_tokens,
            attn_w.num_modality,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            attn_w.q_norm.eps,
            self.softmax_scale,
            self.sp_group_key,
        )
        return attn_w.linear_proj.apply(out, modality_ids)

    def infer_block(
        self,
        block: Magi2PreviewBlockWeights,
        streams: torch.Tensor,
        rope: torch.Tensor,
        modality_ids: torch.Tensor,
        used_tokens: int,
    ) -> torch.Tensor:
        attn_in, h_post, h_res = magi2_mhc_pre_norm_fused_op(
            streams,
            block.mhc_norm.weight,
            block.mhc_attn.phi_fused.tensor,
            block.mhc_attn.alpha_pre.tensor,
            block.mhc_attn.bias_pre.tensor,
            self.mhc_matmul_scale,
            block.mhc_norm.eps,
            block.attention.pre_norm.weight,
            block.attention.pre_norm.eps,
            modality_ids,
            block.num_modality,
            block.attention.num_modality,
        )
        attn_out = self._infer_attention(block.attention, attn_in, rope, modality_ids, used_tokens)
        streams = magi2_mhc_sinkhorn_mix_output_op(
            streams,
            attn_out,
            h_post,
            h_res,
            block.mhc_attn.alpha_post.tensor,
            block.mhc_attn.bias_post.tensor,
            block.mhc_attn.alpha_res.tensor,
            block.mhc_attn.bias_res.tensor,
            self.mhc_matmul_scale,
            self.mhc_sinkhorn_iters,
            self.mhc_eps,
        )

        mlp_in, h_post, h_res = magi2_mhc_pre_norm_fused_op(
            streams,
            block.mhc_norm.weight,
            block.mhc_mlp.phi_fused.tensor,
            block.mhc_mlp.alpha_pre.tensor,
            block.mhc_mlp.bias_pre.tensor,
            self.mhc_matmul_scale,
            block.mhc_norm.eps,
            block.mlp.pre_norm.weight,
            block.mlp.pre_norm.eps,
            modality_ids,
            block.num_modality,
            block.mlp.num_modality,
        )
        if block.is_moe_layer:
            mlp_out = self._infer_moe_mlp(block.mlp, mlp_in, modality_ids, pre_normed=True)
        else:
            mlp_out = self._infer_dense_mlp(block.mlp, mlp_in, modality_ids, pre_normed=True)
        return magi2_mhc_sinkhorn_mix_output_op(
            streams,
            mlp_out,
            h_post,
            h_res,
            block.mhc_mlp.alpha_post.tensor,
            block.mhc_mlp.bias_post.tensor,
            block.mhc_mlp.alpha_res.tensor,
            block.mhc_mlp.bias_res.tensor,
            self.mhc_matmul_scale,
            self.mhc_sinkhorn_iters,
            self.mhc_eps,
        )

    @torch.no_grad()
    def infer_without_offload(self, block_weights: Magi2PreviewTransformerWeights, pre_infer_out: Magi2PreviewPreInferOut) -> torch.Tensor:
        streams = pre_infer_out.streams
        for block_idx, block in enumerate(block_weights.blocks):
            streams = self.run_block(
                block_idx,
                block,
                streams,
                pre_infer_out.rope,
                pre_infer_out.modality_ids,
                pre_infer_out.used_tokens,
            )
        return streams


class Magi2RefinerTransformerInfer(_Magi2BaseTransformerInfer):
    """Legacy MAGI-2-preview Stage 2 Refiner transformer inference (block-sparse FFA + Dense MLP)."""

    def __init__(
        self,
        config: dict,
        arch: Magi2RefinerArchConfig,
        *,
        sp_group: dist.ProcessGroup | None = None,
    ) -> None:
        super().__init__(config, arch, sp_group=sp_group, ep_group=None)

    def _infer_attention(
        self,
        attn_w: Magi2RefinerAttentionWeights,
        x: torch.Tensor,
        rope: torch.Tensor,
        modality_ids: torch.Tensor,
        q_ranges: torch.Tensor,
        k_ranges: torch.Tensor,
    ) -> torch.Tensor:
        normed = apply_modality_rms_norm(x, attn_w.pre_norm.weight, num_modality=attn_w.num_modality, modality_ids=modality_ids, eps=attn_w.pre_norm.eps)
        qkv = attn_w.linear_qkv.apply(normed, modality_ids)
        gate = attn_w.linear_g.apply(normed, modality_ids)
        out = magi2_ffa_block_attn_qkv_op(
            qkv,
            gate,
            attn_w.q_norm.weight,
            attn_w.k_norm.weight,
            rope,
            modality_ids,
            q_ranges,
            k_ranges,
            attn_w.num_modality,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            attn_w.q_norm.eps,
            self.softmax_scale,
            self.sp_group_key,
        )
        return attn_w.linear_proj.apply(out, modality_ids)

    def infer_block(
        self,
        block: Magi2RefinerBlockWeights,
        x: torch.Tensor,
        rope: torch.Tensor,
        modality_ids: torch.Tensor,
        q_ranges: torch.Tensor,
        k_ranges: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self._infer_attention(block.attention, x, rope, modality_ids, q_ranges, k_ranges)
        return x + self._infer_dense_mlp(block.mlp, x, modality_ids, pre_normed=False)

    @torch.no_grad()
    def infer_without_offload(self, block_weights: Magi2RefinerTransformerWeights, pre_infer_out: Magi2RefinerPreInferOut) -> torch.Tensor:
        rows = pre_infer_out.rows
        for block_idx, block in enumerate(block_weights.blocks):
            rows = self.run_block(
                block_idx,
                block,
                rows,
                pre_infer_out.rope,
                pre_infer_out.modality_ids,
                pre_infer_out.q_ranges,
                pre_infer_out.k_ranges,
            )
        return rows
