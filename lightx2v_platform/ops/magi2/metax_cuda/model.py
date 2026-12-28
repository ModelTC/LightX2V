# SPDX-License-Identifier: Apache-2.0
"""C500 block offload and packed resident projections for official MAGI-2."""

from contextlib import nullcontext
from functools import partial

import torch

from lightx2v.models.networks.magi2.base_model import Magi2BaseModel

from .dense_sharding import DenseShardManager
from .infer import MetaXOffloadTransformerInfer, MetaXTransformerInfer


class C500OffloadTransformerInfer(MetaXOffloadTransformerInfer):
    def __init__(self, config, arch, *, sp_group=None, ep_group=None, dense_shards=None):
        super().__init__(config, arch, sp_group=sp_group, ep_group=ep_group)
        self.sync_after_block = config.get("offload_sync_after_block", False)
        if not isinstance(self.sync_after_block, bool):
            raise ValueError("offload_sync_after_block must be a boolean")
        self.dense_shards = dense_shards
        if dense_shards is not None:
            dense_shards.prepare()

    def run_block(self, block_idx, block, *args):
        # Only resident blocks have shards. Prefetched slots already hold a full block.
        manager = self.dense_shards
        with manager.materialize(block_idx) if manager is not None and block_idx in manager.shards else nullcontext():
            result = super().run_block(block_idx, block, *args)
            if self.sync_after_block:
                torch.cuda.synchronize()
            return result

    def close(self):
        try:
            super().close()
        finally:
            if self.dense_shards is not None:
                self.dense_shards.close()


class PlatformBaseModel(Magi2BaseModel):
    def _configure_platform_infer(self):
        if self.config.get("dense_weight_sharding") and (self._loader_mode != "official" or self.param_dtype != torch.bfloat16 or self.lora_path is not None):
            raise ValueError("dense_weight_sharding supports official BF16 MAGI-2 without LoRA")
        self.dense_shards = DenseShardManager.from_config(self.config, self.sp_group)
        self.transformer_infer_class = partial(C500OffloadTransformerInfer, dense_shards=self.dense_shards) if self.cpu_offload else MetaXTransformerInfer

    def _load_streamed_block(self, block_idx, unit_dict):
        super()._load_streamed_block(block_idx, unit_dict)
        if self.dense_shards is not None and block_idx in self.resident_block_indices:
            unit_dict.clear()
            self.dense_shards.shard(block_idx, self.transformer_weights.blocks[block_idx])

    def _load_from_weight_dict(self, weight_dict):
        super()._load_from_weight_dict(weight_dict)
        if self.dense_shards is not None:
            for idx in self.resident_block_indices:
                self.dense_shards.shard(idx, self.transformer_weights.blocks[idx])
