# SPDX-License-Identifier: Apache-2.0
"""Ascend MAGI-2 attention projections and MindIE expert weights."""

from lightx2v.common.modules.weight_module import WeightModule
from lightx2v.models.networks.magi2.weights.common import Magi2ModalityLinearWeights, make_fp32_rms_weight, make_mm_weight, make_tensor_weight

from .mindie_fused_mhmoe import MINDIE_BF16_LEAF_NAMES, MINDIE_FUSED_BF16_MOE_BACKEND, MINDIE_MOE_BACKENDS, MINDIE_PACKED_LEAF_NAMES, MX_GROUP_SIZE


class _MXProjection(Magi2ModalityLinearWeights):
    """Modality-aware container for the offline MX (group-32 E8M0) attention projections."""

    def __init__(self, config, weight_name, **kwargs):
        super().__init__(config, weight_name, **kwargs)
        # MXFP8 stores one byte per element; MXFP4 packs two FP4 values per byte.
        self.elem_factor = 2 if config.get("dit_quant_scheme") == "mxfp4-npu" else 1

    def split_weight_dict(self, weight_dict):
        # The shared splitter handles the weight. Split group-32 scales on the same modality boundaries.
        if self.linears is not None and self.weight_name in weight_dict:
            scales = weight_dict.pop(self.weight_name + "_scale", None)
            if scales is not None:
                k = weight_dict[self.weight_name].shape[-1] * self.elem_factor
                shape = (self.num_modality * self.out_features, k // MX_GROUP_SIZE)
                if scales.shape != shape:
                    raise ValueError(f"{self.weight_name}: expected MX scales {shape}, got {tuple(scales.shape)}")
                for mm, scale in zip(self.linears, scales.chunk(self.num_modality, dim=0)):
                    weight_dict[mm.weight_name + "_scale"] = scale
        super().split_weight_dict(weight_dict)


def projection_weights(config, weight_name, **kwargs):
    scheme = config.get("attn_quant_scheme")
    if scheme:
        config = dict(config, dit_quant_scheme=scheme)
    if config.get("dit_quant_scheme") not in ("mxfp8-npu", "mxfp4-npu"):
        return Magi2ModalityLinearWeights(config, weight_name, **kwargs)
    projection = _MXProjection(config, weight_name, **kwargs)
    for mm in projection.linears or (projection.linear,):
        mm.set_config(config)
    return projection


def moe_weights(layer_idx, config, arch, *, create_cuda_buffer):
    """Keep split/merge in BF16 and match the expert keys produced by the MindIE loader."""
    backend = config.get("magi2_moe_backend")
    if backend not in MINDIE_MOE_BACKENDS:
        return None

    prefix = f"blocks.{layer_idx}.mlp"
    mlp = WeightModule()
    mlp.num_modality = arch.num_modality
    mlp.modality_inter = arch.moe_modality_expert_intermediate_size
    mlp.layer_idx = layer_idx
    mlp.add_module("pre_norm", make_fp32_rms_weight(f"{prefix}.pre_norm.weight", create_cuda_buffer=create_cuda_buffer))
    plain = dict(config, dit_quant_scheme="Default")
    for name in ("split_linear", "merge_linear"):
        mlp.add_module(name, make_mm_weight(plain, f"{prefix}.{name}.weight", create_cuda_buffer=create_cuda_buffer))

    experts = WeightModule()
    names = MINDIE_BF16_LEAF_NAMES if backend == MINDIE_FUSED_BF16_MOE_BACKEND else MINDIE_PACKED_LEAF_NAMES
    for name in names:
        experts.register_parameter(name, make_tensor_weight(f"{prefix}.mindie.{name}", create_cuda_buffer=create_cuda_buffer))
    mlp.add_module("mindie", experts)

    router = WeightModule()
    for name in ("gate", "expert_bias"):
        router.register_parameter(f"router_{name}", make_tensor_weight(f"{prefix}.moe_mlp.router.{name}", create_cuda_buffer=create_cuda_buffer))
    mlp.add_module("mindie_router", router)
    return mlp
