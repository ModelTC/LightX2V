# SPDX-License-Identifier: Apache-2.0
"""Device-specific MAGI-2 construction and weight residency for Moore Threads."""

from __future__ import annotations

import torch.distributed as dist

from lightx2v.models.networks.magi2.base_model import Magi2BaseModel
from lightx2v.models.networks.magi2.infer.post_infer import Magi2PostInfer

from .weights import MusaWeightLoader, validate_fp8_weights


class PlatformPostInfer(Magi2PostInfer):
    def __init__(self, config, arch, *, sp_group=None):
        config = {**config, "token_chunk_size": config.get("token_chunk_size") or 8192}
        super().__init__(config, arch, sp_group=sp_group)


class PlatformBaseModel(Magi2BaseModel):
    """Keep MUSA-specific layout, sharding and postprocessing local to this backend."""

    def _configure_platform_infer(self):
        self.post_infer_class = PlatformPostInfer
        self.dense_weight_sharding = bool(self.config.get("dense_weight_sharding") and self.sp_group is not None and dist.get_world_size(self.sp_group) > 1)
        if self.dense_weight_sharding:
            if self.config.get("magi2_slot_graph"):
                raise ValueError("dense_weight_sharding cannot use magi2_slot_graph")
            from lightx2v_platform.ops.magi2.mthreads_musa.dense_sharding import ShardedMagi2OffloadTransformerInfer, ShardedMagi2TransformerInfer

            self.transformer_infer_class = ShardedMagi2OffloadTransformerInfer if self.cpu_offload else ShardedMagi2TransformerInfer

    def _select_resident_blocks(self, count: int) -> frozenset[int]:
        if "resident_blocks" not in self.config:
            return super()._select_resident_blocks(count)
        spec = self.config["resident_blocks"]
        layers = self.arch_config.num_layers
        if type(spec) is int and 0 <= spec <= layers:
            spec = range(spec)
        if not isinstance(spec, (list, tuple, range)) or any(type(i) is not int or not 0 <= i < layers for i in spec):
            raise ValueError(f"resident_blocks must be a valid count or indices in [0, {layers})")
        return frozenset(spec)

    def _checkpoint_loader(self):
        return MusaWeightLoader(
            pin_cpu=self.pin_cpu_weights,
            hybrid_host_offload=bool(self.config.get("hybrid_host_offload", False)),
            workers=int(self.config.get("load_workers", 8)),
            fp8=self.config.get("dit_quant_scheme") == "fp8-triton",
        )

    def _shard_dense_block(self, block_idx):
        from lightx2v_platform.ops.magi2.mthreads_musa.dense_sharding import shard_dense_weights

        shard_dense_weights(self.transformer_weights.blocks[block_idx], dist.get_rank(self.sp_group), dist.get_world_size(self.sp_group))

    def _load_streamed_block(self, block_idx, unit_dict):
        super()._load_streamed_block(block_idx, unit_dict)
        if self.dense_weight_sharding and block_idx in self.resident_block_indices:
            unit_dict.clear()
            self._shard_dense_block(block_idx)

    def _load_from_weight_dict(self, weight_dict):
        if self.config.get("dit_quant_scheme") == "fp8-triton":
            validate_fp8_weights(weight_dict)
        super()._load_from_weight_dict(weight_dict)
        if self.dense_weight_sharding:
            for idx in sorted(self.resident_block_indices):
                self._shard_dense_block(idx)
