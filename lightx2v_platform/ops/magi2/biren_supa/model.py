# SPDX-License-Identifier: Apache-2.0
"""Use the shared checkpoint stream and resident dense sharding on BR166M."""

from ..model import ShardedMagi2BaseModel
from . import online_expert_scheme
from .weights import BirenCheckpoint, quantize_expert


class PlatformBaseModel(ShardedMagi2BaseModel):
    def _checkpoint_adapter(self):
        return BirenCheckpoint() if self.config.get("dit_quant_scheme") == online_expert_scheme else None

    def _load_from_weight_dict(self, weight_dict):
        self._validate_checkpoint_unit(weight_dict)
        if self.config.get("dit_quant_scheme") == online_expert_scheme:
            # Direct dictionaries already follow the model's interleaved gate/up layout.
            for name in list(weight_dict):
                if name.endswith((".moe_mlp.experts.w13_weight", ".moe_mlp.experts.w2")):
                    tensor = weight_dict.pop(name)
                    weight, scale = quantize_expert(name, tensor.cpu(), interleaved=True)
                    weight_dict[name] = weight.to(tensor.device)
                    weight_dict[name + "_scale"] = scale.to(tensor.device)
        super()._load_from_weight_dict(weight_dict)

    def _validate_checkpoint_unit(self, tensors):
        if any(name.endswith("_scale") for name in tensors):
            raise ValueError("MAGI-2 on BR166M expects unquantized checkpoint weights")
