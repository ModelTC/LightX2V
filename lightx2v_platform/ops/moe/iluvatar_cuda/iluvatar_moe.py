import torch
import torch.nn.functional as F

from lightx2v_platform.ops.moe.template import (
    FusedMoEActivation,
    FusedMoETemplate,
    normalize_fused_moe_inputs,
    validate_fused_moe_output,
    validate_packed_local_experts,
)
from lightx2v_platform.registry_factory import PLATFORM_FUSED_MOE_REGISTER

try:
    import ixformer.inference.functions as ixf
except (ImportError, OSError):
    ixf = None


_IXFORMER_MOE_FUNCTIONS = (
    "moe_compute_token_index",
    "moe_expand_input",
    "moe_w16a16_group_gemm",
    "moe_output_reduce_sum",
)


def _has_ixformer_moe_ops(module) -> bool:
    return module is not None and all(callable(getattr(module, name, None)) for name in _IXFORMER_MOE_FUNCTIONS)


@PLATFORM_FUSED_MOE_REGISTER("iluvatar_moe")
class IluvatarFusedMoE(FusedMoETemplate):
    """Iluvatar local FP16/BF16 MoE backed by IxFormer grouped GEMM kernels."""

    def __init__(
        self,
        fc1_weight: torch.Tensor,
        fc2_weight: torch.Tensor,
        activation: FusedMoEActivation,
        fc1_bias: torch.Tensor | None = None,
        fc2_bias: torch.Tensor | None = None,
    ):
        super().__init__()
        if activation not in {"gelu", "swiglu"}:
            raise ValueError(f"unsupported Iluvatar fused MoE activation {activation!r}; expected 'gelu' or 'swiglu'")

        validate_packed_local_experts(
            fc1_weight,
            fc2_weight,
            activation,
            fc1_bias,
            fc2_bias,
        )
        if fc1_weight.dtype not in {torch.float16, torch.bfloat16}:
            raise TypeError(f"Iluvatar fused MoE supports only torch.float16 or torch.bfloat16 weights; got {fc1_weight.dtype}")

        self.register_parameter("grouped_fc1_weight", fc1_weight.contiguous())
        self.register_parameter("grouped_fc2_weight", fc2_weight.contiguous())
        self.register_parameter("grouped_fc1_bias", None if fc1_bias is None else fc1_bias.contiguous())
        self.register_parameter("grouped_fc2_bias", None if fc2_bias is None else fc2_bias.contiguous())

        self.activation = activation
        self.num_experts = int(fc1_weight.shape[0])
        self.input_size = int(fc1_weight.shape[2])
        self.intermediate_size = int(fc2_weight.shape[2])
        self.output_size = int(fc2_weight.shape[1])

    @property
    def weight_device(self):
        return self.grouped_fc1_weight.device

    @property
    def weight_dtype(self):
        return self.grouped_fc1_weight.dtype

    def _activate(self, projected: torch.Tensor) -> torch.Tensor:
        if self.activation == "gelu":
            return F.gelu(projected, approximate="none")
        value, gate = projected.chunk(2, dim=-1)
        # LightX2V packed SwiGLU stores value first and the SiLU gate second.
        return value * F.silu(gate)

    def _apply_torch_fallback(
        self,
        input: torch.Tensor,
        token_selected_experts: torch.Tensor,
        token_final_scales: torch.Tensor,
        result: torch.Tensor,
    ) -> torch.Tensor:
        result.zero_()
        for expert_idx in range(self.num_experts):
            token_indices, slot_indices = torch.where(token_selected_experts == expert_idx)
            if token_indices.numel() == 0:
                continue
            expert_input = input.index_select(0, token_indices)
            fc1_bias = None if self.grouped_fc1_bias is None else self.grouped_fc1_bias[expert_idx]
            fc2_bias = None if self.grouped_fc2_bias is None else self.grouped_fc2_bias[expert_idx]
            projected = F.linear(expert_input, self.grouped_fc1_weight[expert_idx], fc1_bias)
            activated = self._activate(projected)
            expert_out = F.linear(activated, self.grouped_fc2_weight[expert_idx], fc2_bias)
            scales = token_final_scales[token_indices, slot_indices].unsqueeze(-1)
            weighted = (expert_out.float() * scales).to(result.dtype)
            result.index_add_(0, token_indices, weighted)
        return result

    @torch.no_grad()
    def apply(
        self,
        input: torch.Tensor,
        token_selected_experts: torch.Tensor,
        token_final_scales: torch.Tensor,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if token_selected_experts.dtype not in {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}:
            raise TypeError(f"token_selected_experts must have an integer dtype, got {token_selected_experts.dtype}")
        if not token_final_scales.is_floating_point():
            raise TypeError(f"token_final_scales must have a floating-point dtype, got {token_final_scales.dtype}")

        input, token_selected_experts, token_final_scales = normalize_fused_moe_inputs(
            input,
            token_selected_experts,
            token_final_scales,
        )
        if input.shape[1] != self.input_size:
            raise ValueError(f"input hidden size must be {self.input_size}, got {input.shape[1]}")
        if input.device != self.weight_device:
            raise ValueError(f"input and Iluvatar fused MoE weights must be on the same device, got input={input.device} and weights={self.weight_device}")
        if input.dtype != self.weight_dtype:
            raise TypeError(f"input dtype {input.dtype} must match Iluvatar fused MoE weight dtype {self.weight_dtype}")

        top_k = token_selected_experts.shape[1]
        if top_k < 1 or top_k > self.num_experts:
            raise ValueError(f"top_k must be between 1 and {self.num_experts}, got {top_k}")
        output_shape = (input.shape[0], self.output_size)
        validate_fused_moe_output(output, shape=output_shape, dtype=input.dtype, device=input.device)
        result = output if output is not None else torch.empty(output_shape, dtype=input.dtype, device=input.device)
        if input.shape[0] == 0:
            return result

        if not (input.is_cuda and _has_ixformer_moe_ops(ixf)):
            return self._apply_torch_fallback(input, token_selected_experts, token_final_scales, result)

        num_tokens = input.shape[0]
        total_slots = num_tokens * top_k
        src_to_dst, dst_to_src, expert_sizes_gpu, _ = ixf.moe_compute_token_index(
            token_selected_experts,
            self.num_experts,
        )
        expanded = ixf.moe_expand_input(
            input,
            dst_to_src,
            total_slots,
            top_k,
            src_to_dst=src_to_dst,
        )
        stage1 = ixf.moe_w16a16_group_gemm(
            expanded,
            self.grouped_fc1_weight,
            input.dtype,
            expert_sizes_gpu,
            bias=self.grouped_fc1_bias,
            format="TN",
        )
        activated = self._activate(stage1).contiguous()
        stage2 = ixf.moe_w16a16_group_gemm(
            activated,
            self.grouped_fc2_weight,
            input.dtype,
            expert_sizes_gpu,
            dst_to_src=dst_to_src,
            bias=self.grouped_fc2_bias,
            format="TN",
        )
        ixf.moe_output_reduce_sum(
            stage2.view(num_tokens, top_k, self.output_size),
            token_final_scales,
            output=result,
        )
        return result
