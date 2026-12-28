# SPDX-License-Identifier: Apache-2.0
"""Device-specific MAGI-2 construction and weight residency for Moore Threads."""

from lightx2v.models.networks.magi2.base_model import Magi2BaseModel
from lightx2v.models.networks.magi2.infer.post_infer import Magi2PostInfer

from .dense_sharding import ShardedMagi2OffloadTransformerInfer, ShardedMagi2TransformerInfer, get_dense_sharder
from .weights import get_host_pinner, validate_fp8_weights


def _post_infer(config, arch, *, sp_group):
    # Bound the post-adapter's FP32 workspace without chunking the transformer.
    return Magi2PostInfer({**config, "token_chunk_size": config.get("token_chunk_size") or 8192}, arch, sp_group=sp_group)


class PlatformBaseModel(Magi2BaseModel):
    def _configure_platform_infer(self):
        self.post_infer_class = _post_infer
        self._pin_host_unit = get_host_pinner(self.config)
        self._shard_dense = get_dense_sharder(self.config, self.sp_group)
        if self._shard_dense is not None:
            self.transformer_infer_class = ShardedMagi2OffloadTransformerInfer if self.cpu_offload else ShardedMagi2TransformerInfer

    def _validate_checkpoint_unit(self, tensors):
        if self.config.get("dit_quant_scheme") == "fp8-triton":
            validate_fp8_weights(tensors)
        elif any(name.endswith("_scale") for name in tensors):
            raise ValueError("MAGI-2 BF16 was configured but the checkpoint contains quantization scales")

    def _load_streamed_block(self, block_idx, unit_dict):
        super()._load_streamed_block(block_idx, unit_dict)
        if self._shard_dense is not None and block_idx in self.resident_block_indices:
            unit_dict.clear()
            self._shard_dense(self.transformer_weights.blocks[block_idx])

    def _load_from_weight_dict(self, weight_dict):
        self._validate_checkpoint_unit(weight_dict)
        super()._load_from_weight_dict(weight_dict)
        if self._shard_dense is not None:
            for idx in self.resident_block_indices:
                self._shard_dense(self.transformer_weights.blocks[idx])
