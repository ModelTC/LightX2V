# SPDX-License-Identifier: Apache-2.0
"""Architecture configuration dataclasses for MAGI-2 DiTs."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Magi2ArchConfig:
    num_layers: int = 40
    hidden_size: int = 6144
    num_stream: int = 4
    head_dim: int = 128
    num_heads_q: int = 64
    num_heads_kv: int = 8
    intermediate_size: int = 16384
    mm_layers: tuple[int, ...] = (0, 1, 38, 39)
    video_in_channels: int = 48
    audio_in_channels: int = 64
    text_in_channels: int = 5120

    # MoE heads split the projected width independently of the attention heads.
    num_heads: int = 16
    num_experts: int = 256
    top_k: int = 8
    route_scale: float = 5.16
    split_merge_intermediate_size: int = 8192
    expert_intermediate_size: int = 2048
    shared_expert_intermediate_size: int = 2048
    modality_specific_expert_intermediate_size: int = 2048
    moe_backend: str = "torch"
    moe_chunk_size: int = 0
    fused_ops: bool = False
    attention_backend: str = "auto"

    @property
    def residual_stream_dim(self) -> int:
        return self.num_stream * self.hidden_size

    @property
    def rope_bands(self) -> int:
        return self.hidden_size // self.num_heads_q // 8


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
