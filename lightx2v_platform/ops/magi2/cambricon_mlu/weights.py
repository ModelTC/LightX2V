# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 stacked BF16 weights for Cambricon MLU."""

import torch
import torch.distributed as dist
import torch.nn.functional as F

from lightx2v.common.modules.weight_module import WeightModule
from lightx2v.common.ops.tensor.tensor import DefaultTensor
from lightx2v.models.networks.magi2.kernels import magi2_modality_linear_op
from lightx2v.models.networks.magi2.weights.common import (
    Magi2DenseMLPWeights,
    Magi2ModalityLinearWeights,
    make_fp32_rms_weight,
    make_tensor_weight,
)


class Magi2LinearWeight(DefaultTensor):
    """Gather one projection at a time and keep tokens in the original sequence order."""

    def __init__(self, weight_name, *, num_modality=1, create_cuda_buffer=False):
        super().__init__(weight_name, create_cuda_buffer=create_cuda_buffer)
        self.num_modality = num_modality
        self.group = None

    def apply(self, x, modality_ids=None):
        weight = self.matrix()
        if self.num_modality == 1:
            return F.linear(x.to(weight.dtype), weight)
        return magi2_modality_linear_op(x, [part.t() for part in weight.chunk(self.num_modality)], modality_ids)

    def matrix(self) -> torch.Tensor:
        if self.group is None:
            return self.tensor
        rows, width = self.tensor.shape
        weight = self.tensor.new_empty((rows * dist.get_world_size(self.group), width))
        dist.all_gather_into_tensor(weight, self.tensor, group=self.group)
        return weight


def projection_weights(config, weight_name, *, num_modality, create_cuda_buffer=False, **kwargs):
    if config.get("weight_layout") != "stacked":
        return Magi2ModalityLinearWeights(config, weight_name, num_modality=num_modality, create_cuda_buffer=create_cuda_buffer, **kwargs)
    return Magi2LinearWeight(weight_name, num_modality=num_modality, create_cuda_buffer=create_cuda_buffer)


def _mlp(prefix, num_modality, create_cuda_buffer):
    mlp = WeightModule()
    mlp.num_modality = num_modality
    mlp.add_module("pre_norm", make_fp32_rms_weight(f"{prefix}.pre_norm.weight", create_cuda_buffer=create_cuda_buffer))
    return mlp


def dense_weights(prefix, config, *, num_modality, create_cuda_buffer=False, **kwargs):
    if config.get("weight_layout") != "stacked":
        return Magi2DenseMLPWeights(prefix, config, num_modality=num_modality, create_cuda_buffer=create_cuda_buffer, **kwargs)
    mlp = _mlp(prefix, num_modality, create_cuda_buffer)
    for name in ("up_gate_proj", "down_proj"):
        mlp.add_module(name, Magi2LinearWeight(f"{prefix}.{name}.weight", num_modality=num_modality, create_cuda_buffer=create_cuda_buffer))
    return mlp


def moe_weights(layer_idx, config, arch, *, create_cuda_buffer):
    if config.get("weight_layout") != "stacked":
        return None
    prefix = f"blocks.{layer_idx}.mlp"
    mlp = _mlp(prefix, arch.num_modality, create_cuda_buffer)
    mlp.modality_inter = arch.moe_modality_expert_intermediate_size
    for name in ("split_linear", "merge_linear", "shared_expert_fc1", "shared_expert_fc2"):
        mlp.add_module(name, Magi2LinearWeight(f"{prefix}.{name}.weight", create_cuda_buffer=create_cuda_buffer))
    for name in ("modality_specific_shared_expert_fc1", "modality_specific_shared_expert_fc2"):
        mlp.add_module(name, Magi2LinearWeight(f"{prefix}.{name}.weight", num_modality=arch.num_modality, create_cuda_buffer=create_cuda_buffer))

    expert_weight = make_tensor_weight
    if config.get("magi2_pack_experts"):
        from .packed_expert import Magi2ExpertWeight

        expert_weight = Magi2ExpertWeight
    moe = WeightModule()
    moe.fp8 = False
    moe.has_scales = False
    moe.register_parameter("router_gate", make_tensor_weight(f"{prefix}.moe_mlp.router.gate", create_cuda_buffer=create_cuda_buffer))
    moe.register_parameter("router_expert_bias", make_tensor_weight(f"{prefix}.moe_mlp.router.expert_bias", create_cuda_buffer=create_cuda_buffer))
    moe.register_parameter("experts_w13", expert_weight(f"{prefix}.moe_mlp.experts.w13_weight", create_cuda_buffer=create_cuda_buffer))
    moe.register_parameter("experts_w2", expert_weight(f"{prefix}.moe_mlp.experts.w2", create_cuda_buffer=create_cuda_buffer))
    mlp.add_module("moe_mlp", moe)
    return mlp
