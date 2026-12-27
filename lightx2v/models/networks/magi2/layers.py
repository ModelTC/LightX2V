"""MAGI-2 neural network building blocks (Fourier RoPE, Modality Norm/Linear, mHC, MoE, Attention)."""

from __future__ import annotations

import math

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.weak import WeakTensorKeyDictionary

from lightx2v_platform.ops.magi2 import get_op

from .arch_config import Magi2PreviewArchConfig, Magi2RefinerArchConfig
from .kernels import (
    magi2_ep_moe_overlapped_op,
    magi2_fa3_sink_attn_qkv_op,
    magi2_ffa_block_attn_qkv_op,
    magi2_mhc_pre_norm_fused_op,
    magi2_mhc_sinkhorn_mix_output_op,
    magi2_modality_linear_op,
    magi2_qkvg_linear_op,
    register_process_group,
    swiglu7_interleaved,
)
from .packing import Magi2SegmentLayout

_LOCAL_ROWS_CACHE = WeakTensorKeyDictionary()


def local_rows(index: torch.Tensor, lo: int, hi: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(keep_indices, local_offsets)` for rows in `[lo, hi)`."""
    cached = _LOCAL_ROWS_CACHE.get(index)
    if cached is not None and cached[0] == (lo, hi):
        return cached[1]
    keep = ((index >= lo) & (index < hi)).nonzero().flatten()
    rows = (keep, index.index_select(0, keep) - lo)
    _LOCAL_ROWS_CACHE[index] = ((lo, hi), rows)
    return rows


# ---------------------------------------------------------------------------
# Modality-Aware Linear & RMSNorm
# ---------------------------------------------------------------------------


class Magi2ModalityLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, *, num_modality: int = 1) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_modality = num_modality
        self.weight = nn.Parameter(torch.empty(num_modality * out_features, in_features))

    def forward(self, x: torch.Tensor, modality_ids: torch.Tensor | None = None) -> torch.Tensor:
        if self.num_modality == 1:
            return F.linear(x.to(self.weight.dtype), self.weight)
        return magi2_modality_linear_op(x, self.weight, modality_ids, self.num_modality, self.out_features)


class Magi2ModalityRMSNorm(nn.Module):
    def __init__(self, width: int, *, num_modality: int = 1, eps: float = 1e-6) -> None:
        super().__init__()
        self.width = width
        self.num_modality = num_modality
        self.eps = eps
        # +1.0 offset is folded at checkpoint load time.
        self.weight = nn.Parameter(torch.ones(num_modality * width, dtype=torch.float32))

    def forward(self, x: torch.Tensor, modality_ids: torch.Tensor | None = None, *, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        dtype = out_dtype or x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.num_modality == 1:
            return (xf * self.weight.float()).to(dtype)
        weight = self.weight.float().view(self.num_modality, self.width)
        gathered = weight.index_select(0, modality_ids)
        return (xf * gathered.reshape(-1, *(1,) * (x.dim() - 2), self.width)).to(dtype)


# ---------------------------------------------------------------------------
# Fourier 3D+1D RoPE & Timestep / Modality Adapters
# ---------------------------------------------------------------------------


def freq_bands(num_bands: int, temperature: float = 10000.0) -> torch.Tensor:
    exp = torch.arange(num_bands, dtype=torch.float32) / num_bands
    return 1.0 / (temperature**exp)


class Magi2FourierRope(nn.Module):
    def __init__(self, num_bands: int) -> None:
        super().__init__()
        self.num_bands = num_bands
        self.bands = nn.Parameter(freq_bands(num_bands))

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        positions, sizes, refs = coords[:, -9:].split(3, dim=1)
        scales = (refs - 1) / (sizes - 1)
        scales = torch.where((refs == 1) & (sizes == 1), torch.ones_like(scales), scales)
        centers = (sizes - 1) / 2
        centers = torch.cat([torch.zeros_like(centers[:, :1]), centers[:, 1:]], dim=1)
        pos = (positions - centers) * scales
        if coords.shape[1] == 10:
            pos = torch.cat((coords[:, :1], pos), dim=1)
        proj = pos.unsqueeze(-1) * self.bands
        return torch.cat((proj.sin(), proj.cos()), dim=1).flatten(1)


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    half = dim // 2
    position = position.float()
    div = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=position.device) / half)
    angles = position.unsqueeze(-1) * div.unsqueeze(0)
    return torch.cat((angles.cos(), angles.sin()), dim=-1)


class Magi2PreAdapter(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.stream_dim = config.residual_stream_dim
        self.time_channel_dim = config.time_channel_dim

        self.video_embedder = nn.Linear(config.video_in_channels, self.stream_dim, dtype=torch.float32)
        self.audio_embedder = nn.Linear(config.audio_in_channels, self.stream_dim, dtype=torch.float32)
        self.text_embedder = nn.Linear(config.text_in_channels, self.stream_dim, dtype=torch.float32)
        self.rope = Magi2FourierRope(config.rope_bands)

    def forward(
        self,
        *,
        video: torch.Tensor,
        audio: torch.Tensor | None,
        text: torch.Tensor,
        layout: Magi2SegmentLayout,
        coords: torch.Tensor,
        timestep: torch.Tensor,
        ref_patches: torch.Tensor | None = None,
        ref_special: torch.Tensor | None = None,
        row_range: tuple[int, int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lo, hi = row_range or (0, layout.total_tokens)
        rows = torch.zeros(hi - lo, self.stream_dim, device=video.device, dtype=torch.float32)

        def embed(index, inputs, embedder):
            if row_range is not None:
                keep, local_idx = local_rows(index, lo, hi)
                if keep.numel() == 0:
                    return
                inputs = inputs.index_select(0, keep)
                rows.index_copy_(0, local_idx, embedder(inputs.float()))
            else:
                rows.index_copy_(0, index, embedder(inputs.float()))

        embed(layout.video_index, video, self.video_embedder)
        embed(layout.text_index, text, self.text_embedder)
        if audio is not None and layout.audio_index.numel():
            embed(layout.audio_index, audio, self.audio_embedder)
        if ref_special is not None and layout.ref_special_index.numel():
            embed(layout.ref_special_index, ref_special, self.text_embedder)
        if ref_patches is not None and layout.ref_patch_index.numel():
            embed(layout.ref_patch_index, ref_patches, self.video_embedder)

        if self.time_channel_dim:
            time_embed = sinusoidal_embedding_1d(self.time_channel_dim, timestep[lo:hi])
            rows[:, : self.time_channel_dim] = time_embed.to(rows.dtype)

        return rows, self.rope(coords[lo:hi])

    def forward_indexed(
        self,
        *,
        video: torch.Tensor,
        text: torch.Tensor,
        coords: torch.Tensor,
        orig_indices: torch.Tensor,
        video_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Refiner scan order permutes video rows only, followed by text and repeated tail padding.
        rows = torch.empty(orig_indices.numel(), self.stream_dim, device=video.device, dtype=torch.float32)
        if video_rows:
            rows[:video_rows] = self.video_embedder(video.index_select(0, orig_indices[:video_rows]).float())
        if video_rows < orig_indices.numel():
            text_indices = orig_indices[video_rows:] - video.shape[0]
            rows[video_rows:] = self.text_embedder(text.index_select(0, text_indices).float())
        return rows, self.rope(coords.index_select(0, orig_indices))


class Magi2PostAdapter(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        stream_dim = config.residual_stream_dim
        self.final_norm_video = Magi2ModalityRMSNorm(stream_dim)
        self.final_norm_audio = Magi2ModalityRMSNorm(stream_dim)
        self.final_linear_video = nn.Linear(stream_dim, config.video_in_channels, bias=False, dtype=torch.float32)
        self.final_linear_audio = nn.Linear(stream_dim, config.audio_in_channels, bias=False, dtype=torch.float32)

    def project(self, rows: torch.Tensor, *, layout: Magi2SegmentLayout, start: int) -> torch.Tensor:
        # Both layouts put generated video then audio before any text, references and padding.
        video_end = layout.video_index.numel()
        audio_end = video_end + layout.audio_index.numel()
        n_video = min(len(rows), max(0, video_end - start))
        n_av = min(len(rows), max(0, audio_end - start))
        video_dim = self.final_linear_video.out_features
        audio_dim = self.final_linear_audio.out_features
        width = max(video_dim, audio_dim) if layout.audio_index.numel() else video_dim
        projected = rows.new_zeros((len(rows), width), dtype=torch.float32)
        # Keep the original GEMM row count. Slicing first changes audio rounding and later video steps.
        if n_av:
            x = rows.float()
            if n_video:
                projected[:n_video, :video_dim] = self.final_linear_video(self.final_norm_video(x))[:n_video]
            if n_av > n_video:
                projected[n_video:n_av, :audio_dim] = self.final_linear_audio(self.final_norm_audio(x))[n_video:n_av]
        return projected

    def forward(self, projected: torch.Tensor, *, layout: Magi2SegmentLayout) -> tuple[torch.Tensor, torch.Tensor | None]:
        video_end = layout.video_index.numel()
        audio_end = video_end + layout.audio_index.numel()
        video = projected[:video_end, : self.final_linear_video.out_features].contiguous()
        audio = projected[video_end:audio_end, : self.final_linear_audio.out_features].contiguous() if audio_end > video_end else None
        return video, audio


# ---------------------------------------------------------------------------
# 4-Stream Manifold-Constrained Hyper-Connections (mHC) & MLPs
# ---------------------------------------------------------------------------


class Magi2MHC(nn.Module):
    """Parameter container for 4-stream mHC; `Magi2PreviewBlock` executes via fused mHC custom ops."""

    def __init__(
        self,
        *,
        num_stream: int,
        hidden_size: int,
        alpha_init: float = 0.01,
        sinkhorn_iters: int = 20,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.num_stream = num_stream
        self.hidden_size = hidden_size
        self.sinkhorn_iters = sinkhorn_iters
        self.eps = eps
        self.matmul_scale = 1.0 / math.sqrt(num_stream * hidden_size)

        n = num_stream
        self.phi_fused = nn.Parameter(torch.zeros(n * hidden_size, 2 * n + n * n, dtype=torch.float32))
        self.alpha_pre = nn.Parameter(torch.full((1,), alpha_init, dtype=torch.float32))
        self.alpha_post = nn.Parameter(torch.full((1,), alpha_init, dtype=torch.float32))
        self.alpha_res = nn.Parameter(torch.full((1,), alpha_init, dtype=torch.float32))
        self.bias_pre = nn.Parameter(torch.zeros(n, dtype=torch.float32))
        self.bias_post = nn.Parameter(torch.zeros(n, dtype=torch.float32))
        self.bias_res = nn.Parameter(torch.zeros(n, n, dtype=torch.float32))


class Magi2MultiHeadRouter(nn.Module):
    def __init__(
        self,
        *,
        num_heads: int,
        num_experts: int,
        head_dim: int,
        top_k: int,
        route_scale: float,
        score_func: str = "sigmoid",
        route_norm: bool = True,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_experts = num_experts
        self.head_dim = head_dim
        self.top_k = top_k
        self.route_scale = route_scale
        self.score_func = score_func
        self.route_norm = route_norm

        self.gate = nn.Parameter(torch.empty(num_heads * num_experts, head_dim, dtype=torch.float32))
        self.register_buffer("expert_bias", torch.zeros(num_heads * num_experts, dtype=torch.float32), persistent=True)


class Magi2MultiHeadExperts(nn.Module):
    def __init__(
        self,
        *,
        num_heads: int,
        num_experts_per_head: int,
        head_dim: int,
        intermediate_size: int,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_experts_per_head = num_experts_per_head
        self.num_local_experts = num_heads * num_experts_per_head
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.w13_weight = nn.Parameter(torch.empty(self.num_local_experts, 2 * intermediate_size, head_dim))
        self.w2 = nn.Parameter(torch.empty(self.num_local_experts, head_dim, intermediate_size))


class Magi2MultiHeadMoE(nn.Module):
    def __init__(
        self,
        *,
        num_heads: int,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        top_k: int,
        route_scale: float,
        score_func: str = "sigmoid",
        route_norm: bool = True,
        ep_group: dist.ProcessGroup | None = None,
    ) -> None:
        super().__init__()
        if hidden_size % num_heads:
            raise ValueError(f"hidden_size {hidden_size} must be divisible by num_heads {num_heads}")
        self.ep_group_key = register_process_group(ep_group)
        self.ep_size = 1 if ep_group is None else dist.get_world_size(ep_group)
        self.ep_rank = 0 if ep_group is None else dist.get_rank(ep_group)
        if num_heads % self.ep_size:
            raise ValueError(f"num_heads {num_heads} must be divisible by ep_size {self.ep_size}")

        self.num_heads = num_heads
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.head_dim = hidden_size // num_heads
        self.local_num_heads = num_heads // self.ep_size
        self.top_k = top_k
        self.route_scale = route_scale
        self.score_func = score_func
        self.route_norm = route_norm

        self.router = Magi2MultiHeadRouter(
            num_heads=self.local_num_heads,
            num_experts=num_experts,
            head_dim=self.head_dim,
            top_k=top_k,
            route_scale=route_scale,
            score_func=score_func,
            route_norm=route_norm,
        )
        self.experts = Magi2MultiHeadExperts(
            num_heads=self.local_num_heads,
            num_experts_per_head=num_experts,
            head_dim=self.head_dim,
            intermediate_size=intermediate_size,
        )


class Magi2MoEMLP(nn.Module):
    def __init__(
        self,
        config: Magi2PreviewArchConfig,
        *,
        ep_group: dist.ProcessGroup | None = None,
        overlap_ep: bool = True,
    ) -> None:
        super().__init__()
        hidden = config.hidden_size
        modality = config.num_modality
        shared = config.moe_shared_expert_intermediate_size
        modality_shared = config.moe_modality_expert_intermediate_size

        moe_hidden = config.split_merge_dim

        self.num_modality = modality
        self.modality_inter = modality_shared
        self.overlap_ep = overlap_ep

        self.pre_norm = Magi2ModalityRMSNorm(hidden, num_modality=modality)
        self.split_linear = Magi2ModalityLinear(hidden, moe_hidden)
        self.merge_linear = Magi2ModalityLinear(moe_hidden, hidden)
        self.moe_mlp = Magi2MultiHeadMoE(
            num_heads=config.moe_num_heads,
            num_experts=config.moe_num_experts,
            hidden_size=moe_hidden,
            intermediate_size=config.moe_expert_intermediate_size,
            top_k=config.moe_top_k,
            route_scale=config.moe_route_scale,
            score_func=config.moe_score_func,
            route_norm=config.moe_route_norm,
            ep_group=ep_group,
        )
        self.shared_expert_fc1 = Magi2ModalityLinear(hidden, 2 * shared)
        self.shared_expert_fc2 = Magi2ModalityLinear(shared, hidden)
        self.modality_specific_shared_expert_fc1 = Magi2ModalityLinear(hidden, 2 * modality_shared, num_modality=modality)
        self.modality_specific_shared_expert_fc2 = Magi2ModalityLinear(modality_shared, hidden, num_modality=modality)

    def forward(self, x: torch.Tensor, *, modality_ids: torch.Tensor, pre_normed: bool = False) -> torch.Tensor:
        h = x if pre_normed else self.pre_norm(x, modality_ids)
        moe_in = self.split_linear(h)
        moe = self.moe_mlp
        router = moe.router
        return magi2_ep_moe_overlapped_op(
            h,
            moe_in,
            modality_ids,
            router.gate,
            router.expert_bias,
            moe.experts.w13_weight,
            moe.experts.w2,
            self.merge_linear.weight,
            self.shared_expert_fc1.weight,
            self.shared_expert_fc2.weight,
            self.modality_specific_shared_expert_fc1.weight,
            self.modality_specific_shared_expert_fc2.weight,
            moe.num_heads,
            moe.local_num_heads,
            moe.num_experts,
            moe.top_k,
            moe.route_scale,
            moe.route_norm,
            moe.score_func,
            self.num_modality,
            self.modality_inter,
            moe.ep_group_key,
            self.overlap_ep,
        )


class Magi2DenseMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, *, num_modality: int) -> None:
        super().__init__()
        self.pre_norm = Magi2ModalityRMSNorm(hidden_size, num_modality=num_modality)
        self.up_gate_proj = Magi2ModalityLinear(hidden_size, 2 * intermediate_size, num_modality=num_modality)
        self.down_proj = Magi2ModalityLinear(intermediate_size, hidden_size, num_modality=num_modality)

    def forward(self, x: torch.Tensor, *, modality_ids: torch.Tensor, pre_normed: bool = False) -> torch.Tensor:
        h = x if pre_normed else self.pre_norm(x, modality_ids)
        h = swiglu7_interleaved(self.up_gate_proj(h, modality_ids))
        return self.down_proj(h, modality_ids)


# ---------------------------------------------------------------------------
# Preview & Refiner Attention + Blocks
# ---------------------------------------------------------------------------


class Magi2SinkAttentionModule(nn.Module):
    def __init__(
        self,
        *,
        num_heads: int,
        head_dim: int,
        sink_token_num: int = 1,
        sp_group: dist.ProcessGroup | None = None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.softmax_scale = head_dim**-0.5
        self.sp_group_key = register_process_group(sp_group)
        self.sp_size = 1 if sp_group is None else dist.get_world_size(sp_group)
        self.sp_rank = 0 if sp_group is None else dist.get_rank(sp_group)
        self.sinks = nn.Parameter(torch.zeros(sink_token_num, num_heads, dtype=torch.float32)) if sink_token_num else None

    def local_sinks(self, device: torch.device) -> torch.Tensor:
        if self.sinks is None:
            return torch.empty(0, dtype=torch.float32, device=device)
        sinks = self.sinks[0]
        if self.sp_size <= 1:
            return sinks
        h_local = self.num_heads // self.sp_size
        return sinks[self.sp_rank * h_local : (self.sp_rank + 1) * h_local]


class Magi2PreviewAttention(nn.Module):
    def __init__(self, config: Magi2PreviewArchConfig, *, num_modality: int, sp_group: dist.ProcessGroup | None = None) -> None:
        super().__init__()
        hidden = config.hidden_size
        heads = config.num_attention_heads
        kv_heads = config.num_query_groups
        self.head_dim = config.head_dim
        self.num_heads = heads
        self.num_kv_heads = kv_heads
        self.q_size = heads * self.head_dim
        self.kv_size = kv_heads * self.head_dim
        self.qkv_out = self.q_size + 2 * self.kv_size
        self.num_modality = num_modality
        self.hidden_size = hidden

        self.pre_norm = Magi2ModalityRMSNorm(hidden, num_modality=num_modality)
        self.linear_qkv = Magi2ModalityLinear(hidden, self.qkv_out, num_modality=num_modality)
        self.q_norm = Magi2ModalityRMSNorm(self.head_dim, num_modality=num_modality)
        self.k_norm = Magi2ModalityRMSNorm(self.head_dim, num_modality=num_modality)
        self.linear_g = Magi2ModalityLinear(hidden, heads, num_modality=num_modality)
        self.linear_proj = Magi2ModalityLinear(self.q_size, hidden, num_modality=num_modality)
        self.attn = Magi2SinkAttentionModule(num_heads=heads, head_dim=self.head_dim, sink_token_num=config.sink_token_num, sp_group=sp_group)

    def forward(
        self,
        x: torch.Tensor,
        *,
        rope: torch.Tensor,
        modality_ids: torch.Tensor,
        used_tokens: int,
        pre_normed: bool = False,
    ) -> torch.Tensor:
        normed = x if pre_normed else self.pre_norm(x, modality_ids)
        if self.num_modality == 1:
            qkv, gate = magi2_qkvg_linear_op(normed, self.linear_qkv.weight, self.linear_g.weight).split(
                [self.qkv_out, self.num_heads],
                dim=-1,
            )
        else:
            qkv = self.linear_qkv(normed, modality_ids)
            gate = self.linear_g(normed, modality_ids)

        out = magi2_fa3_sink_attn_qkv_op(
            qkv,
            gate,
            self.q_norm.weight,
            self.k_norm.weight,
            rope,
            modality_ids,
            self.attn.local_sinks(x.device),
            used_tokens,
            self.num_modality,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.q_norm.eps,
            self.attn.softmax_scale,
            self.attn.sp_group_key,
        )
        return self.linear_proj(out, modality_ids)


class Magi2PreviewBlock(nn.Module):
    def __init__(
        self,
        config: Magi2PreviewArchConfig,
        *,
        layer_idx: int,
        sp_group: dist.ProcessGroup | None = None,
        ep_group: dist.ProcessGroup | None = None,
        overlap_ep: bool = True,
    ) -> None:
        super().__init__()
        self.num_stream = config.num_stream
        is_dense = layer_idx in config.mm_layers
        block_modality = config.num_modality if is_dense else 1
        self.block_modality = block_modality

        self.mhc_norm = Magi2ModalityRMSNorm(config.num_stream * config.hidden_size, num_modality=block_modality)
        self.mhc_attn = Magi2MHC(num_stream=config.num_stream, hidden_size=config.hidden_size, alpha_init=config.mhc_alpha_init, sinkhorn_iters=config.mhc_sinkhorn_iters)
        self.mhc_mlp = Magi2MHC(num_stream=config.num_stream, hidden_size=config.hidden_size, alpha_init=config.mhc_alpha_init, sinkhorn_iters=config.mhc_sinkhorn_iters)
        self.attention = Magi2PreviewAttention(config, num_modality=block_modality, sp_group=sp_group)
        self.mlp = Magi2DenseMLP(config.hidden_size, config.dense_intermediate_size, num_modality=config.num_modality) if is_dense else Magi2MoEMLP(config, ep_group=ep_group, overlap_ep=overlap_ep)

    def forward(
        self,
        streams: torch.Tensor,
        *,
        rope: torch.Tensor,
        modality_ids: torch.Tensor,
        used_tokens: int,
    ) -> torch.Tensor:
        attn_in, h_post, h_res = magi2_mhc_pre_norm_fused_op(
            streams,
            self.mhc_norm.weight,
            self.mhc_attn.phi_fused,
            self.mhc_attn.alpha_pre,
            self.mhc_attn.bias_pre,
            self.mhc_attn.matmul_scale,
            self.mhc_norm.eps,
            self.attention.pre_norm.weight,
            self.attention.pre_norm.eps,
            modality_ids,
            self.block_modality,
            self.attention.num_modality,
        )
        attn_out = self.attention(
            attn_in,
            rope=rope,
            modality_ids=modality_ids,
            used_tokens=used_tokens,
            pre_normed=True,
        )
        streams = magi2_mhc_sinkhorn_mix_output_op(
            streams,
            attn_out,
            h_post,
            h_res,
            self.mhc_attn.alpha_post,
            self.mhc_attn.bias_post,
            self.mhc_attn.alpha_res,
            self.mhc_attn.bias_res,
            self.mhc_attn.matmul_scale,
            self.mhc_attn.sinkhorn_iters,
            self.mhc_attn.eps,
        )

        mlp_in, h_post, h_res = magi2_mhc_pre_norm_fused_op(
            streams,
            self.mhc_norm.weight,
            self.mhc_mlp.phi_fused,
            self.mhc_mlp.alpha_pre,
            self.mhc_mlp.bias_pre,
            self.mhc_mlp.matmul_scale,
            self.mhc_norm.eps,
            self.mlp.pre_norm.weight,
            self.mlp.pre_norm.eps,
            modality_ids,
            self.block_modality,
            self.mlp.pre_norm.num_modality,
        )
        mlp_out = self.mlp(mlp_in, modality_ids=modality_ids, pre_normed=True)
        return magi2_mhc_sinkhorn_mix_output_op(
            streams,
            mlp_out,
            h_post,
            h_res,
            self.mhc_mlp.alpha_post,
            self.mhc_mlp.bias_post,
            self.mhc_mlp.alpha_res,
            self.mhc_mlp.bias_res,
            self.mhc_mlp.matmul_scale,
            self.mhc_mlp.sinkhorn_iters,
            self.mhc_mlp.eps,
        )


class Magi2RefinerAttention(nn.Module):
    def __init__(self, config: Magi2RefinerArchConfig, *, num_modality: int, sp_group: dist.ProcessGroup | None = None) -> None:
        super().__init__()
        hidden = config.hidden_size
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_query_groups
        self.num_modality = num_modality
        self.softmax_scale = self.head_dim**-0.5
        self.sp_group_key = register_process_group(sp_group)
        qkv_out = (self.num_heads + 2 * self.num_kv_heads) * self.head_dim
        self.qkv_out = qkv_out

        self.pre_norm = Magi2ModalityRMSNorm(hidden, num_modality=num_modality)
        self.linear_qkv = Magi2ModalityLinear(hidden, qkv_out, num_modality=num_modality)
        self.q_norm = Magi2ModalityRMSNorm(self.head_dim, num_modality=num_modality)
        self.k_norm = Magi2ModalityRMSNorm(self.head_dim, num_modality=num_modality)
        self.linear_g = Magi2ModalityLinear(hidden, self.num_heads, num_modality=num_modality)
        self.linear_proj = Magi2ModalityLinear(self.num_heads * self.head_dim, hidden, num_modality=num_modality)

    def forward(
        self,
        x: torch.Tensor,
        *,
        rope: torch.Tensor,
        modality_ids: torch.Tensor,
        q_ranges: torch.Tensor,
        k_ranges: torch.Tensor,
    ) -> torch.Tensor:
        normed = self.pre_norm(x, modality_ids)
        if self.num_modality == 1:
            qkv, gate = magi2_qkvg_linear_op(normed, self.linear_qkv.weight, self.linear_g.weight).split(
                [self.qkv_out, self.num_heads],
                dim=-1,
            )
        else:
            qkv = self.linear_qkv(normed, modality_ids)
            gate = self.linear_g(normed, modality_ids)

        out = magi2_ffa_block_attn_qkv_op(
            qkv,
            gate,
            self.q_norm.weight,
            self.k_norm.weight,
            rope,
            modality_ids,
            q_ranges,
            k_ranges,
            self.num_modality,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.q_norm.eps,
            self.softmax_scale,
            self.sp_group_key,
        )
        return self.linear_proj(out, modality_ids)


class Magi2RefinerBlock(nn.Module):
    def __init__(self, config: Magi2RefinerArchConfig, *, layer_idx: int, sp_group: dist.ProcessGroup | None = None) -> None:
        super().__init__()
        num_modality = config.num_modality if layer_idx in config.mm_layers else 1
        self.attention = Magi2RefinerAttention(config, num_modality=num_modality, sp_group=sp_group)
        self.mlp = Magi2DenseMLP(config.hidden_size, config.ffn_hidden_size, num_modality=num_modality)

    def forward(
        self,
        x: torch.Tensor,
        *,
        rope: torch.Tensor,
        modality_ids: torch.Tensor,
        q_ranges: torch.Tensor,
        k_ranges: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.attention(x, rope=rope, modality_ids=modality_ids, q_ranges=q_ranges, k_ranges=k_ranges)
        return x + self.mlp(x, modality_ids=modality_ids)


class ForwardContext:
    """A rank's stable modality order for grouped projections and inverse order for attention."""

    def __init__(self, modality: torch.Tensor, valid: int):
        self.modality = modality
        self.perm = torch.argsort(modality, stable=True)
        self.inv_perm = torch.argsort(self.perm)
        self.sizes = torch.bincount(modality, minlength=3).tolist()
        self.valid = valid


class GroupedLinear(nn.Module):
    def __init__(self, in_features, out_features, num_modality=1, dtype=torch.bfloat16):
        super().__init__()
        self.num_modality = num_modality
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(num_modality * out_features, in_features, dtype=dtype))
        self.weight_group = None

    def forward(self, x, sizes=None):
        weights = self.weight
        if self.weight_group is not None:
            weights = x.new_empty((self.num_modality * self.out_features, self.weight.size(1)), dtype=self.weight.dtype)
            dist.all_gather_into_tensor(weights, self.weight, group=self.weight_group)
        if self.num_modality == 1:
            return F.linear(x, weights)
        out = x.new_empty(len(x), self.out_features)
        for rows, result, weight in zip(x.split(sizes), out.split(sizes), weights.chunk(self.num_modality)):
            if len(rows):
                torch.mm(rows, weight.t(), out=result)
        return out


def unscaled_rms(x, eps=1e-6, *, fused=False):
    op = get_op(x, "unscaled_rms") if fused else None
    if op is not None:
        return op(x, eps)
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


@torch.library.custom_op("lightx2v::magi2_round_bf16", mutates_args=())
def _round_bf16(x: torch.Tensor) -> torch.Tensor:
    return x.bfloat16()


@_round_bf16.register_fake
def _round_bf16_fake(x):
    return torch.empty_like(x, dtype=torch.bfloat16)


def _stream_cast(x, dtype):
    # Inductor can elide a BF16 round trip before the next FP32 projection or reduction.
    if torch.compiler.is_compiling() and dtype == torch.bfloat16:
        return _round_bf16(x)
    return x.to(dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim, num_modality=1, out_dtype=None, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_modality * dim, dtype=torch.float32))
        self.num_modality = num_modality
        self.out_dtype = out_dtype
        self.eps = eps

    def forward(self, x, sizes):
        normed = unscaled_rms(x, self.eps)
        dtype = self.out_dtype or x.dtype
        if self.num_modality == 1:
            return _stream_cast(normed * self.weight, dtype)
        out = torch.empty_like(normed, dtype=normed.dtype if torch.compiler.is_compiling() else dtype)
        for rows, result, weight in zip(normed.split(sizes), out.split(sizes), self.weight.chunk(self.num_modality)):
            result.copy_(rows * weight)
        return _stream_cast(out, dtype)


def swiglu7_pair(gate, linear):
    gate = gate.float().clamp(max=7.0)
    return gate * torch.sigmoid(1.702 * gate) * (linear.float().clamp(-7.0, 7.0) + 1)


def swiglu7(x, fused=False):
    op = get_op(x, "swiglu7") if fused else None
    if op is not None:
        return op(x, interleaved=False)
    return swiglu7_pair(*x.chunk(2, dim=-1))


class HyperConnection(nn.Module):
    """The released mHC projection already includes the training-time scale factors."""

    def __init__(self, streams, width, num_modality, fused=False):
        super().__init__()
        self.fused = fused
        self.streams = streams
        logits = 2 * streams + streams**2
        self.proj = GroupedLinear(streams * width, logits, num_modality, dtype=torch.float32)
        self.bias = nn.Parameter(torch.empty(logits, dtype=torch.float32))

    def pre(self, s, ctx):
        n = self.streams
        logits = self.proj(unscaled_rms(s.flatten(1), fused=self.fused), ctx.sizes) + self.bias
        pre, post, residual = logits.split((n, n, n * n), dim=-1)
        mix = residual.view(len(s), n, n).softmax(dim=-1) + 1e-12
        weights = _stream_cast(pre.sigmoid(), s.dtype)
        op = get_op(s, "mix_streams") if self.fused else None
        if op is not None:
            mix, x = op(s, weights, mix)
        else:
            for _ in range(20):
                mix = mix / (mix.sum(-2, keepdim=True) + 1e-12)
                mix = mix / (mix.sum(-1, keepdim=True) + 1e-12)
            x = torch.einsum("tn,tnc->tc", weights.float(), s.float())
        return _stream_cast(2 * post.sigmoid(), s.dtype), _stream_cast(mix, s.dtype), _stream_cast(x, s.dtype)

    def post(self, s, out, post, mix):
        op = get_op(s, "merge_streams") if self.fused else None
        if op is not None:
            return op(s, out, post, mix)
        spread = torch.einsum("tn,tc->tnc", post.float(), out.float())
        return _stream_cast(torch.bmm(mix.float(), s.float()) + spread, s.dtype)
