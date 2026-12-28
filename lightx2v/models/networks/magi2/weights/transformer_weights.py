# SPDX-License-Identifier: Apache-2.0
"""LightX2V WeightModule transformer block containers for official MAGI-2, Preview, and Refiner."""

from __future__ import annotations

from lightx2v.common.modules.weight_module import WeightModule, WeightModuleList
from lightx2v.common.offload.block_loader import OffloadGroup
from lightx2v.models.networks.magi2.arch_config import (
    Magi2ArchConfig,
    Magi2PreviewArchConfig,
    Magi2RefinerArchConfig,
)
from lightx2v.models.networks.magi2.weights.common import (
    Magi2DenseMLPWeights,
    Magi2MoEMLPWeights,
    Magi2ModalityLinearWeights,
    make_fp32_rms_weight,
    make_tensor_weight,
)
from lightx2v_platform.ops.magi2 import get_extension

# ---------------------------------------------------------------------------
# Official MAGI-2 Transformer WeightModules
# ---------------------------------------------------------------------------


class Magi2OfficialMHCWeights(WeightModule):
    """Official MAGI-2 v2 mHC weights (grouped FP32 proj.weight + bias)."""

    def __init__(self, prefix: str, *, num_modality: int, create_cuda_buffer: bool = False) -> None:
        super().__init__()
        self.num_modality = num_modality
        self.register_parameter("proj", make_tensor_weight(f"{prefix}.proj.weight", create_cuda_buffer=create_cuda_buffer))
        self.register_parameter("bias", make_tensor_weight(f"{prefix}.bias", create_cuda_buffer=create_cuda_buffer))


class Magi2OfficialAttentionWeights(WeightModule):
    """Official MAGI-2 GQA + FP32 sigmoid output gate + sinks attention weights."""

    def __init__(
        self,
        prefix: str,
        config: dict,
        arch: Magi2ArchConfig,
        *,
        num_modality: int,
        create_cuda_buffer: bool = False,
    ) -> None:
        super().__init__()
        self.num_modality = num_modality
        qkv_out = (arch.num_attention_heads + 2 * arch.num_query_groups) * arch.head_dim
        projection_weights = get_extension("weights", "projection_weights", Magi2ModalityLinearWeights)

        self.add_module("pre_norm", make_fp32_rms_weight(f"{prefix}.pre_norm.weight", create_cuda_buffer=create_cuda_buffer))
        self.add_module("q_norm", make_fp32_rms_weight(f"{prefix}.q_norm.weight", create_cuda_buffer=create_cuda_buffer))
        self.add_module("k_norm", make_fp32_rms_weight(f"{prefix}.k_norm.weight", create_cuda_buffer=create_cuda_buffer))
        self.register_parameter("sinks", make_tensor_weight(f"{prefix}.attn.sinks", create_cuda_buffer=create_cuda_buffer))
        self.add_module(
            "linear_qkv",
            projection_weights(
                config,
                f"{prefix}.linear_qkv.weight",
                out_features=qkv_out,
                num_modality=num_modality,
                create_cuda_buffer=create_cuda_buffer,
            ),
        )
        self.add_module(
            "linear_g",
            Magi2ModalityLinearWeights(
                config,
                f"{prefix}.linear_g.weight",
                out_features=arch.num_attention_heads,
                num_modality=num_modality,
                force_fp32=True,
                create_cuda_buffer=create_cuda_buffer,
            ),
        )
        self.add_module(
            "linear_proj",
            projection_weights(
                config,
                f"{prefix}.linear_proj.weight",
                out_features=arch.hidden_size,
                num_modality=num_modality,
                create_cuda_buffer=create_cuda_buffer,
            ),
        )


class Magi2BlockWeights(WeightModule):
    """Single official MAGI-2 DiT block WeightModule (4-stream v2 mHC + Attention + Dense/MoE MLP)."""

    def __init__(
        self,
        layer_idx: int,
        config: dict,
        arch: Magi2ArchConfig,
        *,
        create_cuda_buffer: bool = False,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_mm_layer = layer_idx in arch.mm_layers
        self.is_moe_layer = layer_idx in arch.moe_layers
        num_modality = arch.num_modality if self.is_mm_layer else 1
        self.num_modality = num_modality
        prefix = f"blocks.{layer_idx}"

        self.add_module("mhc_attn", Magi2OfficialMHCWeights(f"{prefix}.mhc_attn", num_modality=num_modality, create_cuda_buffer=create_cuda_buffer))
        self.add_module("mhc_mlp", Magi2OfficialMHCWeights(f"{prefix}.mhc_mlp", num_modality=num_modality, create_cuda_buffer=create_cuda_buffer))
        self.add_module(
            "attention",
            Magi2OfficialAttentionWeights(
                f"{prefix}.attention",
                config,
                arch,
                num_modality=num_modality,
                create_cuda_buffer=create_cuda_buffer,
            ),
        )
        if self.is_moe_layer:
            make_moe = get_extension("weights", "moe_weights")
            mlp = make_moe(layer_idx, config, arch, create_cuda_buffer=create_cuda_buffer) if make_moe is not None else None
            if mlp is not None:
                self.add_module("mlp", mlp)
                return
            self.add_module(
                "mlp",
                Magi2MoEMLPWeights(
                    f"{prefix}.mlp",
                    config,
                    hidden_size=arch.hidden_size,
                    split_merge_dim=arch.split_merge_dim,
                    num_modality=arch.num_modality,
                    shared_inter=arch.moe_shared_expert_intermediate_size,
                    modality_inter=arch.moe_modality_expert_intermediate_size,
                    create_cuda_buffer=create_cuda_buffer,
                ),
            )
        else:
            dense_weights = get_extension("weights", "dense_weights", Magi2DenseMLPWeights)
            self.add_module(
                "mlp",
                dense_weights(
                    f"{prefix}.mlp",
                    config,
                    intermediate_size=arch.dense_intermediate_size,
                    hidden_size=arch.hidden_size,
                    num_modality=num_modality,
                    create_cuda_buffer=create_cuda_buffer,
                ),
            )


class _Magi2TwoFamilyTransformerWeights(WeightModule):
    """Base WeightModule managing 2 block families (MM + Main) and optional 2-slot CUDA offload buffers."""

    def __init__(
        self,
        config: dict,
        arch: Magi2ArchConfig | Magi2PreviewArchConfig | Magi2RefinerArchConfig,
        block_factory,
        *,
        resident_block_indices: frozenset[int] = frozenset(),
    ) -> None:
        super().__init__()
        self.config = config
        self.arch_config = arch
        self.resident_block_indices = frozenset(resident_block_indices)
        self.mm_indices = frozenset(arch.mm_layers)

        self.blocks = WeightModuleList([block_factory(i, create_cuda_buffer=False) for i in range(arch.num_layers)])
        self.add_module("blocks", self.blocks)

        self.offload_mm_block_cuda_buffers: WeightModuleList | None = None
        self.offload_main_block_cuda_buffers: WeightModuleList | None = None
        self.offload_mm_group: OffloadGroup | None = None
        self.offload_main_group: OffloadGroup | None = None
        self.mm_offload_indices: list[int] = []
        self.main_offload_indices: list[int] = []

        if config.get("cpu_offload", False) and config.get("offload_granularity", "block") == "block":
            contiguous = bool(config.get("cpu_offload_block_contiguous", False))
            self.mm_offload_indices = sorted(i for i in range(arch.num_layers) if i in self.mm_indices and i not in self.resident_block_indices)
            self.main_offload_indices = sorted(i for i in range(arch.num_layers) if i not in self.mm_indices and i not in self.resident_block_indices)
            if self.mm_offload_indices:
                template_mm = self.mm_offload_indices[0]
                self.offload_mm_block_cuda_buffers = WeightModuleList([block_factory(template_mm, create_cuda_buffer=True) for _ in range(2)])
                self.add_module("offload_mm_block_cuda_buffers", self.offload_mm_block_cuda_buffers)
                if contiguous:
                    self.offload_mm_group = OffloadGroup(
                        [self.blocks[i] for i in self.mm_offload_indices],
                        self.offload_mm_block_cuda_buffers,
                        tuple(f"blocks.{i}." for i in self.mm_offload_indices),
                    )
            if self.main_offload_indices:
                template_main = self.main_offload_indices[0]
                self.offload_main_block_cuda_buffers = WeightModuleList([block_factory(template_main, create_cuda_buffer=True) for _ in range(2)])
                self.add_module("offload_main_block_cuda_buffers", self.offload_main_block_cuda_buffers)
                if contiguous:
                    self.offload_main_group = OffloadGroup(
                        [self.blocks[i] for i in self.main_offload_indices],
                        self.offload_main_block_cuda_buffers,
                        tuple(f"blocks.{i}." for i in self.main_offload_indices),
                    )


class Magi2TransformerWeights(_Magi2TwoFamilyTransformerWeights):
    """Official 40-layer MAGI-2 Transformer WeightModule container."""

    def __init__(self, config: dict, arch: Magi2ArchConfig, *, resident_block_indices: frozenset[int] = frozenset()) -> None:
        super().__init__(
            config,
            arch,
            lambda idx, create_cuda_buffer=False: Magi2BlockWeights(idx, config, arch, create_cuda_buffer=create_cuda_buffer),
            resident_block_indices=resident_block_indices,
        )


# ---------------------------------------------------------------------------
# Legacy MAGI-2-preview & Refiner Transformer WeightModules
# ---------------------------------------------------------------------------


class Magi2PreviewMHCWeights(WeightModule):
    """Legacy Preview v1 mHC weights (phi_fused, alpha_*, bias_*)."""

    def __init__(self, prefix: str, *, create_cuda_buffer: bool = False) -> None:
        super().__init__()
        for attr in ("phi_fused", "alpha_pre", "alpha_post", "alpha_res", "bias_pre", "bias_post", "bias_res"):
            self.register_parameter(attr, make_tensor_weight(f"{prefix}.{attr}", create_cuda_buffer=create_cuda_buffer))


class Magi2PreviewAttentionWeights(WeightModule):
    """Legacy Preview GQA + BF16 gate + sinks attention weights."""

    def __init__(
        self,
        prefix: str,
        config: dict,
        arch: Magi2PreviewArchConfig,
        *,
        num_modality: int,
        create_cuda_buffer: bool = False,
    ) -> None:
        super().__init__()
        self.num_modality = num_modality
        qkv_out = (arch.num_attention_heads + 2 * arch.num_query_groups) * arch.head_dim

        self.add_module("pre_norm", make_fp32_rms_weight(f"{prefix}.pre_norm.weight", create_cuda_buffer=create_cuda_buffer))
        self.add_module("q_norm", make_fp32_rms_weight(f"{prefix}.q_norm.weight", create_cuda_buffer=create_cuda_buffer))
        self.add_module("k_norm", make_fp32_rms_weight(f"{prefix}.k_norm.weight", create_cuda_buffer=create_cuda_buffer))
        self.register_parameter("sinks", make_tensor_weight(f"{prefix}.attn.sinks", create_cuda_buffer=create_cuda_buffer))
        self.add_module(
            "linear_qkv",
            Magi2ModalityLinearWeights(
                config,
                f"{prefix}.linear_qkv.weight",
                out_features=qkv_out,
                num_modality=num_modality,
                create_cuda_buffer=create_cuda_buffer,
            ),
        )
        self.add_module(
            "linear_g",
            Magi2ModalityLinearWeights(
                config,
                f"{prefix}.linear_g.weight",
                out_features=arch.num_attention_heads,
                num_modality=num_modality,
                create_cuda_buffer=create_cuda_buffer,
            ),
        )
        self.add_module(
            "linear_proj",
            Magi2ModalityLinearWeights(
                config,
                f"{prefix}.linear_proj.weight",
                out_features=arch.hidden_size,
                num_modality=num_modality,
                create_cuda_buffer=create_cuda_buffer,
            ),
        )


class Magi2PreviewBlockWeights(WeightModule):
    """Single legacy MAGI-2-preview DiT block WeightModule."""

    def __init__(
        self,
        layer_idx: int,
        config: dict,
        arch: Magi2PreviewArchConfig,
        *,
        create_cuda_buffer: bool = False,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_mm_layer = layer_idx in arch.mm_layers
        self.is_moe_layer = not self.is_mm_layer
        num_modality = arch.num_modality if self.is_mm_layer else 1
        self.num_modality = num_modality
        prefix = f"blocks.{layer_idx}"

        self.add_module("mhc_norm", make_fp32_rms_weight(f"{prefix}.mhc_norm.weight", create_cuda_buffer=create_cuda_buffer))
        self.add_module("mhc_attn", Magi2PreviewMHCWeights(f"{prefix}.mhc_attn", create_cuda_buffer=create_cuda_buffer))
        self.add_module("mhc_mlp", Magi2PreviewMHCWeights(f"{prefix}.mhc_mlp", create_cuda_buffer=create_cuda_buffer))
        self.add_module(
            "attention",
            Magi2PreviewAttentionWeights(
                f"{prefix}.attention",
                config,
                arch,
                num_modality=num_modality,
                create_cuda_buffer=create_cuda_buffer,
            ),
        )
        if self.is_mm_layer:
            self.add_module(
                "mlp",
                Magi2DenseMLPWeights(
                    f"{prefix}.mlp",
                    config,
                    intermediate_size=arch.dense_intermediate_size,
                    hidden_size=arch.hidden_size,
                    num_modality=num_modality,
                    create_cuda_buffer=create_cuda_buffer,
                ),
            )
        else:
            self.add_module(
                "mlp",
                Magi2MoEMLPWeights(
                    f"{prefix}.mlp",
                    config,
                    hidden_size=arch.hidden_size,
                    split_merge_dim=arch.split_merge_dim,
                    num_modality=arch.num_modality,
                    shared_inter=arch.moe_shared_expert_intermediate_size,
                    modality_inter=arch.moe_modality_expert_intermediate_size,
                    create_cuda_buffer=create_cuda_buffer,
                ),
            )


class Magi2PreviewTransformerWeights(_Magi2TwoFamilyTransformerWeights):
    """Legacy 40-layer MAGI-2-preview Stage 1 Transformer WeightModule container."""

    def __init__(self, config: dict, arch: Magi2PreviewArchConfig, *, resident_block_indices: frozenset[int] = frozenset()) -> None:
        super().__init__(
            config,
            arch,
            lambda idx, create_cuda_buffer=False: Magi2PreviewBlockWeights(idx, config, arch, create_cuda_buffer=create_cuda_buffer),
            resident_block_indices=resident_block_indices,
        )


class Magi2RefinerAttentionWeights(WeightModule):
    """Legacy MAGI-2-preview Refiner block-sparse attention weights (no sinks)."""

    def __init__(
        self,
        prefix: str,
        config: dict,
        arch: Magi2RefinerArchConfig,
        *,
        num_modality: int,
        create_cuda_buffer: bool = False,
    ) -> None:
        super().__init__()
        self.num_modality = num_modality
        qkv_out = (arch.num_attention_heads + 2 * arch.num_query_groups) * arch.head_dim

        self.add_module("pre_norm", make_fp32_rms_weight(f"{prefix}.pre_norm.weight", create_cuda_buffer=create_cuda_buffer))
        self.add_module("q_norm", make_fp32_rms_weight(f"{prefix}.q_norm.weight", create_cuda_buffer=create_cuda_buffer))
        self.add_module("k_norm", make_fp32_rms_weight(f"{prefix}.k_norm.weight", create_cuda_buffer=create_cuda_buffer))
        self.add_module(
            "linear_qkv",
            Magi2ModalityLinearWeights(
                config,
                f"{prefix}.linear_qkv.weight",
                out_features=qkv_out,
                num_modality=num_modality,
                create_cuda_buffer=create_cuda_buffer,
            ),
        )
        self.add_module(
            "linear_g",
            Magi2ModalityLinearWeights(
                config,
                f"{prefix}.linear_g.weight",
                out_features=arch.num_attention_heads,
                num_modality=num_modality,
                create_cuda_buffer=create_cuda_buffer,
            ),
        )
        self.add_module(
            "linear_proj",
            Magi2ModalityLinearWeights(
                config,
                f"{prefix}.linear_proj.weight",
                out_features=arch.hidden_size,
                num_modality=num_modality,
                create_cuda_buffer=create_cuda_buffer,
            ),
        )


class Magi2RefinerBlockWeights(WeightModule):
    """Single legacy MAGI-2-preview Stage 2 Refiner block WeightModule."""

    def __init__(
        self,
        layer_idx: int,
        config: dict,
        arch: Magi2RefinerArchConfig,
        *,
        create_cuda_buffer: bool = False,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_mm_layer = layer_idx in arch.mm_layers
        num_modality = arch.num_modality if self.is_mm_layer else 1
        self.num_modality = num_modality
        prefix = f"blocks.{layer_idx}"

        self.add_module(
            "attention",
            Magi2RefinerAttentionWeights(
                f"{prefix}.attention",
                config,
                arch,
                num_modality=num_modality,
                create_cuda_buffer=create_cuda_buffer,
            ),
        )
        self.add_module(
            "mlp",
            Magi2DenseMLPWeights(
                f"{prefix}.mlp",
                config,
                intermediate_size=arch.ffn_hidden_size,
                hidden_size=arch.hidden_size,
                num_modality=num_modality,
                create_cuda_buffer=create_cuda_buffer,
            ),
        )


class Magi2RefinerTransformerWeights(_Magi2TwoFamilyTransformerWeights):
    """Legacy 36-layer MAGI-2-preview Stage 2 Refiner Transformer WeightModule container."""

    def __init__(self, config: dict, arch: Magi2RefinerArchConfig, *, resident_block_indices: frozenset[int] = frozenset()) -> None:
        super().__init__(
            config,
            arch,
            lambda idx, create_cuda_buffer=False: Magi2RefinerBlockWeights(idx, config, arch, create_cuda_buffer=create_cuda_buffer),
            resident_block_indices=resident_block_indices,
        )
