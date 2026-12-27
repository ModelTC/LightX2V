# SPDX-License-Identifier: Apache-2.0
"""Reusable LightX2V WeightModule building blocks for MAGI-2 family DiTs."""

from __future__ import annotations

import torch

from lightx2v.common.modules.weight_module import WeightModule
from lightx2v.models.networks.magi2.kernels import (
    cached_modality_runs,
    magi2_modality_fp8_blockwise_linear_op,
    magi2_modality_fp8_linear_op,
    magi2_modality_linear_op,
)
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
    if mm_type == "biren-w8a16-moe":
        mm_type = "Default"
        if config.get("do_mm_calib", False):
            mm_type = "Calib"
    mm = MM_WEIGHT_REGISTER[mm_type](
        weight_name,
        bias_name,
        create_cuda_buffer=create_cuda_buffer,
    )
    if mm_type == "fp8-f16-accum":
        mm.enable_fp8_f16_accum(config["dit_fp8_activation_qmax"])
    if bias_name is None:
        mm.bias = None
    return mm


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


_MODALITY_NAMES = ("video", "audio", "text")


def _modality_attr_name(modality_idx: int) -> str:
    return _MODALITY_NAMES[modality_idx] if modality_idx < len(_MODALITY_NAMES) else f"m{modality_idx}"


def modality_weight_name(weight_name: str, modality_idx: int) -> str:
    suffix = _modality_attr_name(modality_idx)
    if weight_name.endswith(".weight"):
        return f"{weight_name.removesuffix('.weight')}.{suffix}.weight"
    return f"{weight_name}.{suffix}"


def is_plain_floating_mm(mm_w, *, dtype: torch.dtype | None = None) -> bool:
    if getattr(mm_w, "has_lora_branch", False) or not hasattr(mm_w, "weight") or mm_w.weight is None:
        return False
    if dtype is not None:
        return mm_w.weight.dtype == dtype
    return mm_w.weight.dtype in (torch.bfloat16, torch.float16, torch.float32)


def expand_modality_weights(root: WeightModule, weight_dict) -> None:
    """Split stacked `[num_modality * out, in]` checkpoint weights into per-modality MMWeight keys in-place."""
    if isinstance(root, Magi2ModalityLinearWeights):
        root.split_weight_dict(weight_dict)
        return
    for module in root._modules.values():
        if isinstance(module, WeightModule):
            expand_modality_weights(module, weight_dict)


class Magi2ModalityLinearWeights(WeightModule):
    """Modality-aware linear container built exclusively on LightX2V MM_WEIGHT_REGISTER modules.

    When `num_modality == 1`, wraps one shared `MMWeight` (`self.linear`).
    When `num_modality > 1`, splits the stacked checkpoint tensor into `num_modality` independent
    `MMWeight` child modules (`video` / `audio` / `text`) so quantization, LoRA, and offload apply uniformly.
    """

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
        self.weight_name = weight_name
        self.out_features = out_features
        self.num_modality = num_modality
        self.force_fp32 = force_fp32
        self.fp8_triton = not force_fp32 and config.get("dit_quant_scheme") == "fp8-triton"
        self.fp8_mate = not force_fp32 and config.get("dit_quant_scheme") == "fp8-mate"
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
            self.linears = None
        else:
            self.linear = None
            per_modality = []
            for m in range(num_modality):
                mm = make_mm_weight(
                    config,
                    modality_weight_name(weight_name, m),
                    None,
                    force_fp32=force_fp32,
                    create_cuda_buffer=create_cuda_buffer,
                )
                self.add_module(_modality_attr_name(m), mm)
                per_modality.append(mm)
            self.linears = tuple(per_modality)

    def split_weight_dict(self, weight_dict) -> None:
        if self.num_modality <= 1 or self.weight_name not in weight_dict:
            return
        stacked = weight_dict.pop(self.weight_name)
        expected_rows = self.num_modality * self.out_features
        if stacked.shape[0] != expected_rows:
            raise ValueError(f"{self.weight_name}: expected {expected_rows} stacked rows for {self.num_modality} modalities, got {tuple(stacked.shape)}")
        scales = weight_dict.pop(self.weight_name + "_scale", None)
        blockwise_scale = False
        if scales is not None:
            if scales.shape == (expected_rows, 1):
                blockwise_scale = False
            elif self.out_features % 128 == 0 and stacked.shape[1] % 128 == 0 and scales.shape == (expected_rows // 128, stacked.shape[1] // 128):
                blockwise_scale = True
            else:
                raise ValueError(f"{self.weight_name}: expected ({expected_rows}, 1) per-channel or ({expected_rows // 128}, {stacked.shape[1] // 128}) blockwise scales, got {tuple(scales.shape)}")
        for m, chunk in enumerate(stacked.chunk(self.num_modality, dim=0)):
            key = modality_weight_name(self.weight_name, m)
            weight_dict[key] = chunk.clone()
            if scales is not None:
                if blockwise_scale:
                    sr = self.out_features // 128
                    weight_dict[key + "_scale"] = scales.narrow(0, m * sr, sr).clone()
                else:
                    weight_dict[key + "_scale"] = scales.narrow(0, m * self.out_features, self.out_features)

    def load(self, weight_dict):
        self.split_weight_dict(weight_dict)
        return super().load(weight_dict)

    @property
    def is_plain_bf16(self) -> bool:
        if self.linear is not None:
            return is_plain_floating_mm(self.linear, dtype=torch.bfloat16)
        assert self.linears is not None
        return all(is_plain_floating_mm(mm, dtype=torch.bfloat16) for mm in self.linears)

    @property
    def actual_weights(self) -> list[torch.Tensor]:
        """Return transposed `[in_features, out_features]` weights for fused custom ops."""
        if self.linear is not None:
            return [self.linear._get_actual_weight()]
        assert self.linears is not None
        return [mm._get_actual_weight() for mm in self.linears]

    @property
    def fp8_scales(self) -> list[torch.Tensor]:
        linears = self.linears if self.linears is not None else (self.linear,)
        return [mm.weight_scale for mm in linears]

    def _apply_mm(self, mm_w, x: torch.Tensor) -> torch.Tensor:
        if self.force_fp32:
            return mm_w.apply(x.float())
        if is_plain_floating_mm(mm_w) and x.dtype != mm_w.weight.dtype:
            x = x.to(mm_w.weight.dtype)
        return mm_w.apply(x)

    def apply(self, x: torch.Tensor, modality_ids: torch.Tensor | None = None) -> torch.Tensor:
        if torch.compiler.is_compiling() and not self.force_fp32:
            # The FP8 extension and host modality runs must stay outside Dynamo tracing.
            linears = self.linears if self.linear is None else (self.linear,)
            qmax = getattr(linears[0], "fp8_activation_qmax", None)
            if qmax is not None and all(mm.fp8_accum_dtype == torch.float16 and mm.fp8_activation_qmax == qmax and not mm.has_lora_branch for mm in linears):
                return magi2_modality_fp8_linear_op(x, self.actual_weights, self.fp8_scales, modality_ids, qmax)
        if self.linear is not None:
            return self._apply_mm(self.linear, x)
        assert self.linears is not None and modality_ids is not None
        if self.fp8_mate and not any(mm.has_lora_branch for mm in self.linears):
            return magi2_modality_fp8_blockwise_linear_op(x, self.actual_weights, self.fp8_scales, modality_ids)
        if self.fp8_triton and not any(mm.has_lora_branch for mm in self.linears):
            return magi2_modality_fp8_linear_op(x, self.actual_weights, self.fp8_scales, modality_ids)
        if all(is_plain_floating_mm(mm) for mm in self.linears):
            return magi2_modality_linear_op(x, [mm._get_actual_weight() for mm in self.linears], modality_ids)
        runs = cached_modality_runs(modality_ids)
        if len(runs) == 1:
            return self._apply_mm(self.linears[runs[0][2]], x)
        out: torch.Tensor | None = None
        for start, count, modality in runs:
            seg = self._apply_mm(self.linears[modality], x.narrow(0, start, count))
            if out is None:
                out = seg.new_empty((*x.shape[:-1], seg.shape[-1]))
            out.narrow(0, start, count).copy_(seg)
        assert out is not None
        return out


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

    def __init__(self, prefix: str, *, create_cuda_buffer: bool = False, fp8: bool = False) -> None:
        super().__init__()
        self.fp8 = fp8
        if fp8:
            self.register_parameter("w13_scale", make_tensor_weight(f"{prefix}.experts.w13_weight_scale", create_cuda_buffer=create_cuda_buffer))
            self.register_parameter("w2_scale", make_tensor_weight(f"{prefix}.experts.w2_scale", create_cuda_buffer=create_cuda_buffer))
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
        self.add_module(
            "moe_mlp", Magi2MultiHeadMoEWeights(f"{prefix}.moe_mlp", create_cuda_buffer=create_cuda_buffer, fp8=config.get("dit_quant_scheme") in ("fp8-triton", "fp8-f16-accum", "fp8-mate", "biren-w8a16-moe"))
        )
