# SPDX-License-Identifier: Apache-2.0
"""LightX2V BaseTransformerInfer implementations for official MAGI-2, Preview, and Refiner."""

from __future__ import annotations

import math
import os
import time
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
    _modality_fp8_blockwise_gemm_prequant,
    get_gate_bf16x3,
    get_magi2_sage_attn2,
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
    swiglu7_fp8_1x128,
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
from lightx2v_platform.base.global_var import AI_DEVICE

torch_device_module = getattr(torch, AI_DEVICE)


def _is_plain_bf16_mm(mm_w) -> bool:
    return not getattr(mm_w, "has_lora_branch", False) and hasattr(mm_w, "weight") and mm_w.weight is not None and mm_w.weight.dtype == torch.bfloat16


class _DenseShardGatherManager:
    """Pure-PyTorch per-block all_gather manager for 8-GPU sharded Dense weights with 1- or 2-slot staging."""

    _ALIGN_BYTES = 256

    def __init__(
        self,
        blocks,
        device: torch.device,
        *,
        gather_group: dist.ProcessGroup,
        async_gather: bool = True,
    ) -> None:
        self.device = device
        self.gather_group = gather_group
        self.world_size = dist.get_world_size(gather_group)
        self.async_gather = bool(async_gather)
        self.block_plans: dict[int, list[tuple[object, tuple[int, ...], torch.dtype, int, int]]] = {}

        # Biren SUPA dual-die layout crashes libsuccl when viewing a uint8 flat buffer as bfloat16.
        # Allocate native-dtype slot buffers on SUPA when all sharded leaves share one dtype.
        sharded_dtypes = {
            leaf._dense_shard_dtype
            for block in blocks
            for _, leaf in block.named_weight_leaves()
            if getattr(leaf, "_dense_shard", None) is not None
        }
        self._native_dtype: torch.dtype | None = next(iter(sharded_dtypes)) if (device.type == "supa" and len(sharded_dtypes) == 1) else None
        elem_size = 1 if self._native_dtype is None else torch.empty((), dtype=self._native_dtype).element_size()
        align_units = max(1, self._ALIGN_BYTES // elem_size)

        max_block_units = 0
        for idx, block in enumerate(blocks):
            entries: list[tuple[object, tuple[int, ...], torch.dtype, int, int]] = []
            offset = 0
            for _, leaf in block.named_weight_leaves():
                shard = getattr(leaf, "_dense_shard", None)
                if shard is None:
                    continue
                full_shape = leaf._dense_shard_full_shape
                dtype = leaf._dense_shard_dtype
                if self._native_dtype is not None:
                    nunits = shard.numel() * self.world_size
                else:
                    nunits = shard.numel() * shard.element_size() * self.world_size
                entries.append((leaf, full_shape, dtype, offset, nunits))
                offset = (offset + nunits + align_units - 1) & ~(align_units - 1)
            if entries:
                self.block_plans[idx] = entries
                if offset > max_block_units:
                    max_block_units = offset

        buf_dtype = self._native_dtype if self._native_dtype is not None else torch.uint8
        max_block_bytes = max_block_units * elem_size
        self.num_slots = 2 if (self.async_gather and len(self.block_plans) > 1) else 1
        self.slot_buffers: list[torch.Tensor] = [torch.empty(max_block_units, dtype=buf_dtype, device=device) for _ in range(self.num_slots)] if max_block_units > 0 else []
        self.comm_stream = torch_device_module.Stream(device=device) if self.num_slots > 1 else None
        self.ready_events = [torch_device_module.Event() for _ in range(self.num_slots)] if self.num_slots > 1 else []
        self.free_events = [torch_device_module.Event() for _ in range(self.num_slots)] if self.num_slots > 1 else []
        self._slot_used = [False] * self.num_slots
        if max_block_bytes > 0:
            logger.info(
                f"[magi2] initialized dense shard gather manager: {len(self.block_plans)} sharded blocks, {self.num_slots} slot(s) x {max_block_bytes / (1024**3):.2f} GiB, dtype={buf_dtype}, async={self.num_slots > 1}"
            )

    @property
    def enabled(self) -> bool:
        return bool(self.slot_buffers)

    def _gather_into_slot(self, slot_idx: int, block_idx: int) -> None:
        entries = self.block_plans.get(block_idx)
        if not entries:
            return
        buf = self.slot_buffers[slot_idx]
        for leaf, _, dtype, offset, nunits in entries:
            dst = buf.narrow(0, offset, nunits)
            if self._native_dtype is not None:
                dist.all_gather_into_tensor(dst, leaf._dense_shard.contiguous().reshape(-1), group=self.gather_group)
            else:
                src_u8 = leaf._dense_shard.view(torch.uint8).reshape(-1)
                dist.all_gather_into_tensor(dst, src_u8, group=self.gather_group)

    def prefetch(self, slot_idx: int, block_idx: int) -> None:
        if block_idx not in self.block_plans:
            return
        if self.comm_stream is not None:
            with torch_device_module.stream(self.comm_stream):
                if self._slot_used[slot_idx]:
                    self.comm_stream.wait_event(self.free_events[slot_idx])
                self._gather_into_slot(slot_idx, block_idx)
                self.ready_events[slot_idx].record(self.comm_stream)
        else:
            self._gather_into_slot(slot_idx, block_idx)

    def bind(self, slot_idx: int, block_idx: int, compute_stream) -> list[object]:
        entries = self.block_plans.get(block_idx)
        if not entries:
            return []
        if self.comm_stream is not None:
            compute_stream.wait_event(self.ready_events[slot_idx])
        buf = self.slot_buffers[slot_idx]
        bound: list[object] = []
        for leaf, full_shape, dtype, offset, nunits in entries:
            if self._native_dtype is not None:
                leaf.weight = buf.narrow(0, offset, nunits).view(full_shape)
            else:
                leaf.weight = buf.narrow(0, offset, nunits).view(dtype).view(full_shape)
            bound.append(leaf)
        return bound

    def unbind(self, slot_idx: int, bound_leaves: list[object], compute_stream) -> None:
        for leaf in bound_leaves:
            leaf.weight = leaf._dense_shard
        if bound_leaves and self.comm_stream is not None:
            self.free_events[slot_idx].record(compute_stream)
            self._slot_used[slot_idx] = True

    def close(self) -> None:
        self.slot_buffers.clear()
        self.block_plans.clear()
        self.comm_stream = None
        self.ready_events.clear()
        self.free_events.clear()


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
        self.mm_indices = frozenset(arch.mm_layers)
        self.head_dim = arch.head_dim
        self.num_heads = arch.num_attention_heads
        self.num_kv_heads = arch.num_query_groups
        self.softmax_scale = self.head_dim**-0.5
        local_q = self.num_heads // self.sp_size
        self._sink_start = self.sp_rank * local_q
        self._sink_end = self._sink_start + local_q

        self.infer_func = self.infer_without_offload
        self._dense_shard_mgr: _DenseShardGatherManager | None = None
        self.init_compile(config)
        self._profile_block = os.environ.get("MAGI2_PROFILE_BLOCK", "0") == "1" and (not dist.is_initialized() or dist.get_rank() == 0)
        self._prof_step = 0
        self._prof_events: list[tuple[str, object, object]] = []
        self._prof_cpu_ms: dict[str, float] = {}

    def _prof_reset(self) -> None:
        self._prof_events.clear()
        self._prof_cpu_ms.clear()

    def _prof_record_cpu(self, key: str, ms: float) -> None:
        self._prof_cpu_ms[key] = self._prof_cpu_ms.get(key, 0.0) + ms

    def _prof_start(self):
        ev = torch_device_module.Event(enable_timing=True)
        ev.record(torch_device_module.current_stream())
        return ev

    def _prof_end(self, key: str, start_ev) -> None:
        end_ev = torch_device_module.Event(enable_timing=True)
        end_ev.record(torch_device_module.current_stream())
        self._prof_events.append((key, start_ev, end_ev))

    def _prof_flush(self, step_wall_s: float) -> None:
        if not self._profile_block:
            return
        self._prof_step += 1
        torch_device_module.synchronize()
        totals: dict[str, float] = {}
        counts: dict[str, int] = {}
        for key, s_ev, e_ev in self._prof_events:
            dt = float(s_ev.elapsed_time(e_ev))
            totals[key] = totals.get(key, 0.0) + dt
            counts[key] = counts.get(key, 0) + 1
        gpu_parts = ", ".join(f"{k}={totals[k]:.1f}ms({counts[k]})" for k in sorted(totals, key=lambda x: -totals[x]))
        cpu_parts = ", ".join(f"{k}={v:.1f}ms" for k, v in sorted(self._prof_cpu_ms.items(), key=lambda kv: -kv[1]))
        logger.info(f"[magi2 prof] step={self._prof_step} wall={step_wall_s * 1000:.1f}ms | GPU: {gpu_parts}" + (f" | CPU: {cpu_parts}" if cpu_parts else ""))
        self._prof_reset()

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

    def init_dense_shard_manager(
        self,
        block_weights,
        device: torch.device,
        *,
        gather_group: dist.ProcessGroup,
        async_gather: bool = True,
    ) -> None:
        mgr = _DenseShardGatherManager(
            block_weights.blocks,
            device,
            gather_group=gather_group,
            async_gather=async_gather,
        )
        self._dense_shard_mgr = mgr if mgr.enabled else None

    def close(self) -> None:
        self.compiled_blocks.clear()
        if self._dense_shard_mgr is not None:
            self._dense_shard_mgr.close()
            self._dense_shard_mgr = None

    def _infer_dense_mlp(
        self,
        mlp_w: Magi2DenseMLPWeights,
        x: torch.Tensor,
        modality_ids: torch.Tensor,
        *,
        pre_normed: bool = False,
    ) -> torch.Tensor:
        h = x if pre_normed else apply_modality_rms_norm(x, mlp_w.pre_norm.weight, num_modality=mlp_w.num_modality, modality_ids=modality_ids, eps=mlp_w.pre_norm.eps)
        gu = mlp_w.up_gate_proj.apply(h, modality_ids)
        down = mlp_w.down_proj
        if down.fp8_mate and down.linears is not None and not any(mm.has_lora_branch for mm in down.linears):
            hq, hs = swiglu7_fp8_1x128(gu)
            del gu
            return _modality_fp8_blockwise_gemm_prequant(hq, hs, down.actual_weights, down.fp8_scales, modality_ids, h.dtype)
        h = swiglu7_interleaved(gu)
        del gu
        return down.apply(h, modality_ids)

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
                mlp_w.modality_specific_shared_expert_fc1.fp8_scales if (moe.fp8 and hasattr(mlp_w.merge_linear, "weight_scale")) else [],
                mlp_w.modality_specific_shared_expert_fc2.fp8_scales if (moe.fp8 and hasattr(mlp_w.merge_linear, "weight_scale")) else [],
                moe.w13_scale.tensor if moe.fp8 else None,
                moe.w2_scale.tensor if moe.fp8 else None,
                mlp_w.merge_linear.weight_scale if (moe.fp8 and hasattr(mlp_w.merge_linear, "weight_scale")) else None,
                mlp_w.shared_expert_fc1.weight_scale if (moe.fp8 and hasattr(mlp_w.shared_expert_fc1, "weight_scale")) else None,
                mlp_w.shared_expert_fc2.weight_scale if (moe.fp8 and hasattr(mlp_w.shared_expert_fc2, "weight_scale")) else None,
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
            self.attn_type = "sage_attn2"
        self.sage2_load_balance = config.get("sage2_load_balance", True)
        if self.attn_type in ("sage_attn2", "sage_attn2_triton"):
            get_magi2_sage_attn2()
        self.mhc_sinkhorn_iters = arch.mhc_sinkhorn_iters
        self.mhc_eps = 1e-12
        self.mhc_rms_eps = 1e-6
        self._chunk_ids = None

    def _modality_chunks(self, ids, chunk):
        # Keep views alive across layers so cached_modality_runs sees the same keys.
        if self.use_compile:
            return ids.split(chunk)
        if self._chunk_ids is not ids or self._chunk_size != chunk:
            self._chunk_ids = ids
            self._chunk_size = chunk
            self._chunk_views = split_modality_ids(ids, chunk)
        return self._chunk_views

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
    ) -> torch.Tensor:
        prof = self._profile_block and not self.use_compile
        ev = self._prof_start() if prof else None
        qkv = attn_w.linear_qkv.apply(x, modality_ids)
        gate = attn_w.linear_g.apply(x, modality_ids)
        if prof:
            self._prof_end("attn_qkvg", ev)
            ev = self._prof_start()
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
        )
        if prof:
            self._prof_end("attn_core", ev)
            ev = self._prof_start()
        res = attn_w.linear_proj.apply(out, modality_ids)
        if prof:
            self._prof_end("attn_proj", ev)
        return res

    def infer_block(
        self,
        block: Magi2BlockWeights,
        streams: torch.Tensor,
        rope: torch.Tensor,
        modality_ids: torch.Tensor,
        used_tokens: int,
    ) -> torch.Tensor:
        _bidx = getattr(block, "layer_idx", getattr(block, "block_index", -1))
        if self._profile_block and self._prof_step == 0 and _bidx in (0, 1, 2, 8, 20, 38):
            logger.info(f"[magi2 step1 trace] entering block {_bidx} (alloc={torch_device_module.memory_allocated()/1024**3:.2f} GiB)")
        prof = self._profile_block and not self.use_compile
        ev = self._prof_start() if prof else None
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
        if prof:
            self._prof_end("mhc_pre", ev)
        attn_out = self._infer_attention(block.attention, attn_in, rope, modality_ids, used_tokens)
        ev = self._prof_start() if prof else None
        streams = self._mix(streams, attn_out, h_post, h_res)
        del attn_in, attn_out
        if prof:
            self._prof_end("mhc_post", ev)
            ev = self._prof_start()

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
        if prof:
            self._prof_end("mhc_pre", ev)
            ev = self._prof_start()
        project = self._infer_moe_mlp if block.is_moe_layer else self._infer_dense_mlp
        chunk = self.config.get("token_chunk_size")
        if chunk and len(mlp_in) > chunk:
            # Token-wise MLPs need no overlap. All SP ranks have the same padded length.
            for rows, ids in zip(mlp_in.split(chunk), self._modality_chunks(modality_ids, chunk)):
                rows.copy_(project(block.mlp, rows, ids, pre_normed=True))
            mlp_out = mlp_in
        else:
            mlp_out = project(block.mlp, mlp_in, modality_ids, pre_normed=True)
        if prof:
            self._prof_end("mlp_moe" if block.is_moe_layer else "mlp_dense", ev)
            ev = self._prof_start()
        out = self._mix(streams, mlp_out, h_post, h_res)
        if prof:
            self._prof_end("mhc_post", ev)
        return out

    @torch.no_grad()
    def infer_without_offload(self, block_weights: Magi2TransformerWeights, pre_infer_out: Magi2PreInferOut) -> torch.Tensor:
        t0 = time.perf_counter() if self._profile_block else 0.0
        if self._profile_block:
            self._prof_reset()
        streams = pre_infer_out.streams
        mgr = self._dense_shard_mgr
        if mgr is not None and mgr.enabled:
            compute_stream = torch_device_module.current_stream()
            num_blocks = len(block_weights.blocks)
            if mgr.num_slots > 1:
                mgr.prefetch(0, 0)
            for block_idx, block in enumerate(block_weights.blocks):
                cur_slot = block_idx % mgr.num_slots
                if mgr.num_slots == 1:
                    ev = self._prof_start() if self._profile_block else None
                    mgr.prefetch(cur_slot, block_idx)
                    if self._profile_block:
                        self._prof_end("dense_ag", ev)
                else:
                    if block_idx + 1 < num_blocks:
                        mgr.prefetch((block_idx + 1) % mgr.num_slots, block_idx + 1)
                bound = mgr.bind(cur_slot, block_idx, compute_stream)
                try:
                    streams = self.run_block(
                        block_idx,
                        block,
                        streams,
                        pre_infer_out.rope,
                        pre_infer_out.modality_ids,
                        pre_infer_out.used_tokens,
                    )
                finally:
                    mgr.unbind(cur_slot, bound, compute_stream)
        else:
            for block_idx, block in enumerate(block_weights.blocks):
                streams = self.run_block(
                    block_idx,
                    block,
                    streams,
                    pre_infer_out.rope,
                    pre_infer_out.modality_ids,
                    pre_infer_out.used_tokens,
                )
        if self._profile_block:
            self._prof_flush(time.perf_counter() - t0)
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
