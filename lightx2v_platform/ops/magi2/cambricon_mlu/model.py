# SPDX-License-Identifier: Apache-2.0
"""Stacked BF16 weights and reusable block offload slots for official MAGI-2 on MLU."""

import torch
import torch.distributed as dist

from lightx2v.common.offload.resident import uniform_resident_indices
from lightx2v.models.networks.magi2.base_model import Magi2BaseModel, _leaf_gpu_and_cpu_tensors

from .checkpoint import MluCheckpoint, checkpoint_weight_sizes
from .kernels import stacked_moe_chunk_size


class PlatformBaseModel(Magi2BaseModel):
    def _plan_residency(self, *, initially_on_cpu):
        config = self.config
        self.stacked = self._loader_mode == "official" and config.get("weight_layout") == "stacked"
        if self.stacked:
            parallel = config.get("parallel") or {}
            self.linear_group = self.sp_group if parallel.get("shard_linear") else None
            self.pin_cpu_weights = bool(config.get("magi2_pin_cpu_weights", config.get("pin_cpu_memory", True)))
            if self.param_dtype != torch.bfloat16 or self.dit_quantized or config.get("dit_quant_scheme") not in (None, "Default") or config.get("do_mm_calib") or self.lora_path:
                raise ValueError("MAGI-2 stacked weights require plain BF16")
            if config.get("use_compile") or config.get("magi2_slot_graph") or config.get("token_chunk_size"):
                raise ValueError("Stacked MAGI-2 requires eager inference without token_chunk_size")
            block_offload = self.cpu_offload and self.offload_granularity == "block"
            if config.get("magi2_pack_experts") and not (block_offload and self.pin_cpu_weights and self.device.type == "mlu"):
                raise ValueError("magi2_pack_experts requires pinned BF16 block offload on MLU")
            if self.cpu_offload_block_contiguous and (not self.pin_cpu_weights or config.get("magi2_pack_experts")):
                raise ValueError("Contiguous block offload requires pinned, uncompressed weights")
            self._dynamic_slots = block_offload and not self.cpu_offload_block_contiguous
        self._buffers_released = self._dynamic_slots
        super()._plan_residency(initially_on_cpu=initially_on_cpu)

    def _plan_block_residency(self):
        budget = float(self.config.get("magi2_block_resident_gb", 0)) if self.stacked else 0
        if budget > 0:
            self._plan_block_budget(budget)
        else:
            super()._plan_block_residency()

    def _plan_block_budget(self, budget_gb: float) -> None:
        linear_size = dist.get_world_size(self.linear_group) if self.linear_group is not None else 1
        adapters, sizes = checkpoint_weight_sizes(self.model_path, self.shard, linear_size)
        remaining = int(budget_gb * 1024**3)
        self.adapters_on_device = self.config.get("pre_post_resident", True)
        if self.adapters_on_device:
            remaining -= adapters

        # An entirely resident family no longer needs its two device slots.
        mm = set(self.arch_config.mm_layers)
        families = (sorted(mm), sorted(set(sizes) - mm))
        remaining -= sum(2 * sizes[group[0]] for group in families if group)
        resident = set()
        for group in families:
            if not group:
                continue
            size = sizes[group[0]]
            count = max(0, remaining // size)
            if remaining >= (len(group) - 2) * size:
                resident.update(group)
                remaining -= (len(group) - 2) * size
            else:
                resident.update(group[i] for i in uniform_resident_indices(len(group), count))
                remaining -= count * size
        self.resident_block_indices = frozenset(resident)

    def _configure_platform_infer(self):
        # Retain the shared pre-adapter, transformer blocks and post-adapter.
        self._moe_chunk_size = self.config.get("moe_chunk_size", 0) if self.stacked else None

    def _checkpoint_adapter(self):
        if not self.stacked:
            return None
        return MluCheckpoint(
            self.config,
            self.shard,
            self.sp_group,
            self.linear_group,
            arch=self.arch_config,
            unpinned_cpu=(self._initially_on_cpu or self._use_hybrid) and not self.pin_cpu_weights,
        )

    def _build_weight_containers(self):
        super()._build_weight_containers()
        if not self.stacked:
            return
        if self.linear_group is not None:
            from .weights import Magi2LinearWeight

            for _, leaf in self.transformer_weights.named_weight_leaves():
                if isinstance(leaf, Magi2LinearWeight):
                    leaf.group = self.linear_group
        self._reserve_experts()

    def _reserve_experts(self) -> None:
        if not self.config.get("magi2_pack_experts"):
            return
        arch = self.arch_config
        experts = self.shard.local_num_heads * arch.moe_num_experts
        dim = arch.split_merge_dim // arch.moe_num_heads
        width = arch.moe_expert_intermediate_size
        for idx in self.transformer_weights.main_offload_indices:
            block = self.transformer_weights.blocks[idx]
            if block.is_moe_layer:
                moe = block.mlp.moe_mlp
                moe.experts_w13.reserve(torch.Size((experts, 2 * width, dim)))
                moe.experts_w2.reserve(torch.Size((experts, dim, width)))

    def _set_block_buffers(self, *, release: bool) -> None:
        weights = self.transformer_weights
        for indices, slots in (
            (weights.mm_offload_indices, weights.offload_mm_block_cuda_buffers),
            (weights.main_offload_indices, weights.offload_main_block_cuda_buffers),
        ):
            if not indices:
                continue
            template = weights.blocks[indices[0]]
            for slot in slots:
                for (_, source), (_, target) in zip(template.named_weight_leaves(), slot.named_weight_leaves(), strict=True):
                    for attr, _, cpu in _leaf_gpu_and_cpu_tensors(source):
                        if release:
                            setattr(target, attr, None)
                            buffer = None
                        elif isinstance(cpu, torch.Tensor):
                            buffer = torch.empty_like(cpu, device=self.device)
                        else:
                            # Packed experts retain the shape and dtype of the original BF16 matrix.
                            buffer = torch.empty(cpu.shape, dtype=cpu.dtype, device=self.device)
                        setattr(target, f"{attr}_cuda_buffer", buffer)
        self._buffers_released = release

    def _clear_staging(self):
        if self.config.get("magi2_pack_experts") and getattr(self.transformer_infer, "load_stream", None) is not None:
            from lightx2v_platform.ops.offload.cambricon_mlu import clear_staging_buffers

            clear_staging_buffers(self.transformer_infer.load_stream)

    def close(self):
        super().close()
        self._clear_staging()

    def release_block_buffers(self) -> None:
        if self._dynamic_slots and not self._buffers_released:
            self.transformer_infer.reset_offload_managers()
            self._clear_staging()
            self._set_block_buffers(release=True)

    def _run_with_residency(self, fn):
        if self._buffers_released:
            with self._device_slot_ctx():
                try:
                    self._set_block_buffers(release=False)
                except BaseException:
                    # A partial allocation must not keep memory alive on retry.
                    self._set_block_buffers(release=True)
                    raise
        token = stacked_moe_chunk_size.set(self._moe_chunk_size)
        try:
            return super()._run_with_residency(fn)
        finally:
            stacked_moe_chunk_size.reset(token)
