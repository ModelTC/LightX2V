# SPDX-License-Identifier: Apache-2.0
"""Device-specific MAGI-2 construction and weight residency for Moore Threads."""

from lightx2v.models.networks.magi2.infer.post_infer import Magi2PostInfer

from ..model import ShardedMagi2BaseModel
from .weights import get_host_pinner, validate_fp8_weights


def _post_infer(config, arch, *, sp_group):
    # Bound the post-adapter's FP32 workspace without chunking the transformer.
    return Magi2PostInfer({**config, "token_chunk_size": config.get("token_chunk_size") or 8192}, arch, sp_group=sp_group)


class PlatformBaseModel(ShardedMagi2BaseModel):
    def _configure_platform_infer(self):
        self.post_infer_class = _post_infer
        self._pin_host_unit = get_host_pinner(self.config)
        super()._configure_platform_infer()

    def _validate_checkpoint_unit(self, tensors):
        if self.config.get("dit_quant_scheme") == "fp8-triton":
            validate_fp8_weights(tensors)
        elif any(name.endswith("_scale") for name in tensors):
            raise ValueError("MAGI-2 BF16 was configured but the checkpoint contains quantization scales")

    def _load_from_weight_dict(self, weight_dict):
        self._validate_checkpoint_unit(weight_dict)
        super()._load_from_weight_dict(weight_dict)
