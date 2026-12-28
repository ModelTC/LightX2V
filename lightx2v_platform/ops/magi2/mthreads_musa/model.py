# SPDX-License-Identifier: Apache-2.0
"""Device-specific MAGI-2 construction and weight residency for Moore Threads."""

from lightx2v.models.networks.magi2.base_model import Magi2BaseModel
from lightx2v.models.networks.magi2.infer.post_infer import Magi2PostInfer

from .dense_sharding import ShardedMagi2OffloadTransformerInfer, ShardedMagi2TransformerInfer, get_dense_sharder
from .weights import MusaWeightLoader, validate_fp8_weights


def _post_infer(config, arch, *, sp_group):
    # Bound the post-adapter's FP32 workspace without chunking the transformer.
    return Magi2PostInfer({**config, "token_chunk_size": config.get("token_chunk_size") or 8192}, arch, sp_group=sp_group)


class PlatformBaseModel(Magi2BaseModel):
    def _configure_platform_infer(self):
        self.post_infer_class = _post_infer
        self._shard_dense = get_dense_sharder(self.config, self.sp_group)
        if self._shard_dense is not None:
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
        return MusaWeightLoader(self.config, pin_cpu=self.pin_cpu_weights)

    def _load_streamed_block(self, block_idx, unit_dict):
        super()._load_streamed_block(block_idx, unit_dict)
        if self._shard_dense is not None and block_idx in self.resident_block_indices:
            unit_dict.clear()
            self._shard_dense(self.transformer_weights.blocks[block_idx])

    def _load_from_weight_dict(self, weight_dict):
        # Direct dictionaries bypass both streaming hooks above.
        if self.config.get("dit_quant_scheme") == "fp8-triton":
            validate_fp8_weights(weight_dict)
        super()._load_from_weight_dict(weight_dict)
        if self._shard_dense is not None:
            for idx in self.resident_block_indices:
                self._shard_dense(self.transformer_weights.blocks[idx])
