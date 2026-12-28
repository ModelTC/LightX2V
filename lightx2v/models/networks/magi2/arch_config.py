# SPDX-License-Identifier: Apache-2.0
"""Architecture configuration dataclasses for MAGI-2 Preview and Refiner DiTs."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Magi2PreviewArchConfig:
    num_layers: int = 40
    hidden_size: int = 3072
    head_dim: int = 128
    num_attention_heads: int = 24
    num_query_groups: int = 24
    num_channels_latents: int = 48

    num_stream: int = 4
    mhc_alpha_init: float = 0.01
    mhc_sinkhorn_iters: int = 20

    mm_layers: tuple[int, ...] = (0, 1, 38, 39)
    dense_intermediate_size: int = 8192

    moe_num_heads: int = 12
    moe_num_experts: int = 256
    moe_top_k: int = 6
    moe_expert_intermediate_size: int = 1280
    moe_shared_expert_intermediate_size: int = 1280
    moe_modality_expert_intermediate_size: int = 1280
    split_merge_intermediate_size: int | None = None
    moe_route_scale: float = 4.9
    moe_score_func: str = "sigmoid"
    moe_route_norm: bool = True

    sink_token_num: int = 1
    rope_bands: int = 16
    rotary_dim: int = 96
    time_channel_dim: int = 64
    num_modality: int = 3

    video_in_channels: int = 48
    audio_in_channels: int = 64
    text_in_channels: int = 5120
    vae_stride: tuple[int, int, int] = (8, 16, 16)

    @property
    def residual_stream_dim(self) -> int:
        return self.num_stream * self.hidden_size

    @property
    def split_merge_dim(self) -> int:
        return self.split_merge_intermediate_size or self.hidden_size


@dataclass(frozen=True)
class Magi2RefinerArchConfig:
    num_layers: int = 30
    hidden_size: int = 4096
    head_dim: int = 128
    num_attention_heads: int = 32
    num_query_groups: int = 8
    num_channels_latents: int = 48

    mm_layers: tuple[int, ...] = (0, 1, 28, 29)
    ffn_hidden_size: int = 10920

    block_t_size: int = 8
    block_size: int = 4
    block_t_radius: int = 2
    block_h_radius: int = 2
    block_w_radius: int = 2

    rope_bands: int = 16
    rotary_dim: int = 96
    num_modality: int = 3
    time_channel_dim: int = 0

    video_in_channels: int = 48
    audio_in_channels: int = 64
    text_in_channels: int = 5120
    vae_stride: tuple[int, int, int] = (4, 16, 16)

    @property
    def num_stream(self) -> int:
        return 1

    @property
    def residual_stream_dim(self) -> int:
        return self.hidden_size


@dataclass(frozen=True)
class Magi2ArchConfig:
    """Architecture configuration for official single-stage MAGI-2 MoE DiT."""

    num_layers: int = 40
    hidden_size: int = 6144
    head_dim: int = 128
    num_attention_heads: int = 64
    num_query_groups: int = 8
    num_channels_latents: int = 48

    num_stream: int = 4
    mhc_sinkhorn_iters: int = 20

    mm_layers: tuple[int, ...] = (0, 1, 38, 39)
    moe_layers: tuple[int, ...] = tuple(range(2, 38))
    dense_intermediate_size: int = 16384

    moe_num_heads: int = 16
    moe_num_experts: int = 256
    moe_top_k: int = 8
    moe_expert_intermediate_size: int = 2048
    moe_shared_expert_intermediate_size: int = 2048
    moe_modality_expert_intermediate_size: int = 2048
    split_merge_intermediate_size: int | None = 8192
    moe_route_scale: float = 5.16
    moe_score_func: str = "sigmoid"
    moe_route_norm: bool = True

    use_multimodal_rope: bool = True
    sink_token_num: int = 1
    time_channel_dim: int = 64
    num_modality: int = 3

    video_in_channels: int = 48
    audio_in_channels: int = 64
    text_in_channels: int = 5120
    vae_stride: tuple[int, int, int] = (4, 16, 16)

    @property
    def residual_stream_dim(self) -> int:
        return self.num_stream * self.hidden_size

    @property
    def split_merge_dim(self) -> int:
        return self.split_merge_intermediate_size or self.hidden_size

    @property
    def rope_head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def rope_bands(self) -> int:
        return self.rope_head_dim // 8

    @property
    def rotary_dim(self) -> int:
        return (8 if self.use_multimodal_rope else 6) * self.rope_bands
