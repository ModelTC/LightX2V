# SPDX-License-Identifier: Apache-2.0
"""Reusable LightX2V WeightModule building blocks for MAGI-2 family DiTs."""

from __future__ import annotations

import torch

from lightx2v.common.modules.weight_module import WeightModule
from lightx2v.models.networks.magi2.kernels import magi2_modality_linear_op
from lightx2v.utils.registry_factory import (
    MM_WEIGHT_REGISTER,
    RMS_WEIGHT_REGISTER,
    TENSOR_REGISTER,
)


def make_mm_weight(
    config: dict,
    weight_name: str,
    bias_name: str | None = None,
    *,
    force_fp32: bool = False,
    create_cuda_buffer: bool = False,
):
    """Create a registered LightX2V MMWeight (quantization/LoRA/offload-ready)."""
    if force_fp32:
        mm_type = "Default-ForceFp32"
    else:
        mm_type = config.get("dit_quant_scheme", "Default")
        if config.get("do_mm_calib", False):
            mm_type = "Calib"
    return MM_WEIGHT_REGISTER[mm_type](
        weight_name,
        bias_name,
        create_cuda_buffer=create_cuda_buffer,
    )


def make_fp32_rms_weight(
    weight_name: str,
    *,
    create_cuda_buffer: bool = False,
    eps: float = 1e-6,
):
    """Create a registered LightX2V RMSWeight keeping FP32 precision across resident and offload buffers."""
    rms = RMS_WEIGHT_REGISTER["torch"](
        weight_name,
        create_cuda_buffer=create_cuda_buffer,
        eps=eps,
    )
    rms.infer_dtype = torch.float32
    return rms


def make_tensor_weight(tensor_name: str, *, create_cuda_buffer: bool = False):
    """Create a registered LightX2V DefaultTensor weight (preserves exact dtype across resident/offload)."""
    return TENSOR_REGISTER["Default"](tensor_name, create_cuda_buffer=create_cuda_buffer)


def apply_modality_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    num_modality: int,
    modality_ids: torch.Tensor | None = None,
    eps: float = 1e-6,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """FP32 RMSNorm supporting both single-modality and multi-modality stacked weights."""
    dtype = out_dtype or x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if num_modality == 1:
        return (xf * weight.float()).to(dtype)
    assert modality_ids is not None
    width = x.shape[-1]
    gathered = weight.float().view(num_modality, width).index_select(0, modality_ids)
    return (xf * gathered.reshape(-1, *(1,) * (x.dim() - 2), width)).to(dtype)


class Magi2ModalityLinearWeights(WeightModule):
    """Modality-aware linear weight container built on LightX2V WeightModule + MM_WEIGHT_REGISTER / TENSOR_REGISTER."""

    def __init__(
        self,
        config: dict,
        weight_name: str,
        *,
        out_features: int,
        num_modality: int = 1,
        force_fp32: bool = False,
        create_cuda_buffer: bool = False,
    ) -> None:
        super().__init__()
        self.out_features = out_features
        self.num_modality = num_modality
        self.force_fp32 = force_fp32
        if num_modality == 1:
            self.add_module(
                "linear",
                make_mm_weight(
                    config,
                    weight_name,
                    None,
                    force_fp32=force_fp32,
                    create_cuda_buffer=create_cuda_buffer,
                ),
            )
            self.weight_tensor = None
        else:
            self.linear = None
            self.register_parameter("weight_tensor", make_tensor_weight(weight_name, create_cuda_buffer=create_cuda_buffer))

    @property
    def raw_weight(self) -> torch.Tensor:
        """Return [num_modality * out_features, in_features] weight view (for fused custom ops)."""
        if self.linear is not None:
            return self.linear._get_actual_weight().t()
        assert self.weight_tensor is not None
        return self.weight_tensor.tensor

    def apply(self, x: torch.Tensor, modality_ids: torch.Tensor | None = None) -> torch.Tensor:
        if self.linear is not None:
            if self.force_fp32:
                return self.linear.apply(x.float())
            if hasattr(self.linear, "weight") and self.linear.weight is not None and x.dtype != self.linear.weight.dtype:
                x = x.to(self.linear.weight.dtype)
            return self.linear.apply(x)
        assert self.weight_tensor is not None and modality_ids is not None
        return magi2_modality_linear_op(x, self.weight_tensor.tensor, modality_ids, self.num_modality, self.out_features)


class Magi2DenseMLPWeights(WeightModule):
    """Dense SwiGLU7 MLP weights (used in MM layers of official/preview MAGI-2 and all Refiner layers)."""

    def __init__(
        self,
        prefix: str,
        config: dict,
        *,
        intermediate_size: int,
        hidden_size: int,
        num_modality: int,
        create_cuda_buffer: bool = False,
    ) -> None:
        super().__init__()
        self.num_modality = num_modality
        self.add_module("pre_norm", make_fp32_rms_weight(f"{prefix}.pre_norm.weight", create_cuda_buffer=create_cuda_buffer))
        self.add_module(
            "up_gate_proj",
            Magi2ModalityLinearWeights(
                config,
                f"{prefix}.up_gate_proj.weight",
                out_features=2 * intermediate_size,
                num_modality=num_modality,
                create_cuda_buffer=create_cuda_buffer,
            ),
        )
        self.add_module(
            "down_proj",
            Magi2ModalityLinearWeights(
                config,
                f"{prefix}.down_proj.weight",
                out_features=hidden_size,
                num_modality=num_modality,
                create_cuda_buffer=create_cuda_buffer,
            ),
        )


class Magi2MultiHeadMoEWeights(WeightModule):
    """EP-sharded Multi-Head MoE router and expert tensor weights."""

    def __init__(self, prefix: str, *, create_cuda_buffer: bool = False) -> None:
        super().__init__()
        self.register_parameter("router_gate", make_tensor_weight(f"{prefix}.router.gate", create_cuda_buffer=create_cuda_buffer))
        self.register_parameter("router_expert_bias", make_tensor_weight(f"{prefix}.router.expert_bias", create_cuda_buffer=create_cuda_buffer))
        self.register_parameter("experts_w13", make_tensor_weight(f"{prefix}.experts.w13_weight", create_cuda_buffer=create_cuda_buffer))
        self.register_parameter("experts_w2", make_tensor_weight(f"{prefix}.experts.w2", create_cuda_buffer=create_cuda_buffer))


class Magi2MoEMLPWeights(WeightModule):
    """Full MoE MLP weights (split/merge, shared expert, per-modality shared expert, routed MoE)."""

    def __init__(
        self,
        prefix: str,
        config: dict,
        *,
        hidden_size: int,
        split_merge_dim: int,
        num_modality: int,
        shared_inter: int,
        modality_inter: int,
        create_cuda_buffer: bool = False,
    ) -> None:
        super().__init__()
        self.num_modality = num_modality
        self.modality_inter = modality_inter
        self.add_module("pre_norm", make_fp32_rms_weight(f"{prefix}.pre_norm.weight", create_cuda_buffer=create_cuda_buffer))
        self.add_module(
            "split_linear",
            make_mm_weight(config, f"{prefix}.split_linear.weight", None, create_cuda_buffer=create_cuda_buffer),
        )
        self.add_module(
            "merge_linear",
            make_mm_weight(config, f"{prefix}.merge_linear.weight", None, create_cuda_buffer=create_cuda_buffer),
        )
        self.add_module(
            "shared_expert_fc1",
            make_mm_weight(config, f"{prefix}.shared_expert_fc1.weight", None, create_cuda_buffer=create_cuda_buffer),
        )
        self.add_module(
            "shared_expert_fc2",
            make_mm_weight(config, f"{prefix}.shared_expert_fc2.weight", None, create_cuda_buffer=create_cuda_buffer),
        )
        self.add_module(
            "modality_specific_shared_expert_fc1",
            Magi2ModalityLinearWeights(
                config,
                f"{prefix}.modality_specific_shared_expert_fc1.weight",
                out_features=2 * modality_inter,
                num_modality=num_modality,
                create_cuda_buffer=create_cuda_buffer,
            ),
        )
        self.add_module(
            "modality_specific_shared_expert_fc2",
            Magi2ModalityLinearWeights(
                config,
                f"{prefix}.modality_specific_shared_expert_fc2.weight",
                out_features=hidden_size,
                num_modality=num_modality,
                create_cuda_buffer=create_cuda_buffer,
            ),
        )
        self.add_module("moe_mlp", Magi2MultiHeadMoEWeights(f"{prefix}.moe_mlp", create_cuda_buffer=create_cuda_buffer))
