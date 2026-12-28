# SPDX-License-Identifier: Apache-2.0
"""Share resident dense weight sharding across MAGI-2 platform backends."""

from lightx2v.models.networks.magi2.base_model import Magi2BaseModel

from .dense_sharding import ShardedMagi2OffloadTransformerInfer, ShardedMagi2TransformerInfer, get_dense_sharder


class ShardedMagi2BaseModel(Magi2BaseModel):
    def _configure_platform_infer(self):
        self._shard_dense = get_dense_sharder(self.config, self.sp_group)
        if self._shard_dense is not None:
            self.transformer_infer_class = ShardedMagi2OffloadTransformerInfer if self.cpu_offload else ShardedMagi2TransformerInfer

    def _load_streamed_block(self, block_idx, unit_dict):
        super()._load_streamed_block(block_idx, unit_dict)
        if self._shard_dense is not None and block_idx in self.resident_block_indices:
            unit_dict.clear()
            self._shard_dense(self.transformer_weights.blocks[block_idx])

    def _load_from_weight_dict(self, weight_dict):
        super()._load_from_weight_dict(weight_dict)
        if self._shard_dense is not None:
            for idx in self.resident_block_indices:
                self._shard_dense(self.transformer_weights.blocks[idx])
