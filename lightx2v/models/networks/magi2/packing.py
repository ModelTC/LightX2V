"""Packed sequence layout, 9D RoPE coordinates, SP sharding, and Refiner block-grid utilities."""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
import torch.distributed as dist
import torch.nn.functional as F

MAGI2_MODALITY_VIDEO = 0
MAGI2_MODALITY_AUDIO = 1
MAGI2_MODALITY_TEXT = 2

AUDIO_TIME_COMPRESSION = 8
AUDIO_LATENT_FPS = 25.0
AUDIO_LATENT_DIM = 64
REF_IMAGE_TIME_GAP = 2

MAGI2_CLIP_SECONDS = 10.0
MAGI2_PREVIEW_FPS = 12.5
MAGI2_REFINER_FPS = 25
MAGI2_NUM_FRAMES = 249
# LightX2V convention is [H, W]
MAGI2_RESOLUTIONS = ((1088, 1920), (512, 896))

BETA_START = 0.00085
BETA_END = 0.0120
NUM_TRAIN_TIMESTEPS = 1000
SEQ_BUCKET = 1024


@dataclass(frozen=True)
class Magi2PreviewArchConfig:
    num_layers: int = 40
    hidden_size: int = 3072
    head_dim: int = 128
    num_attention_heads: int = 24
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
class Magi2SegmentLayout:
    total_tokens: int
    video_index: torch.Tensor
    audio_index: torch.Tensor
    text_index: torch.Tensor
    modality_ids: torch.Tensor
    video_latent_thw: tuple[int, int, int]
    ref_special_index: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.long))
    ref_patch_index: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.long))


@dataclass(frozen=True)
class SpShardPlan:
    sp_size: int
    sp_rank: int
    orig_len: int
    local_len: int
    local_real_len: int
    local_pad: int
    num_pad: int


def build_sp_shard_plan(total_tokens: int, sp_group: dist.ProcessGroup | None) -> SpShardPlan:
    sp_size = 1 if sp_group is None else dist.get_world_size(sp_group)
    sp_rank = 0 if sp_group is None else dist.get_rank(sp_group)
    if sp_size <= 1:
        return SpShardPlan(
            sp_size=1,
            sp_rank=0,
            orig_len=total_tokens,
            local_len=total_tokens,
            local_real_len=total_tokens,
            local_pad=0,
            num_pad=0,
        )
    local_len = math.ceil(total_tokens / sp_size)
    padded_total = local_len * sp_size
    num_pad = padded_total - total_tokens
    start = sp_rank * local_len
    end = min(start + local_len, total_tokens)
    local_real_len = max(0, end - start)
    local_pad = local_len - local_real_len
    return SpShardPlan(
        sp_size=sp_size,
        sp_rank=sp_rank,
        orig_len=total_tokens,
        local_len=local_len,
        local_real_len=local_real_len,
        local_pad=local_pad,
        num_pad=num_pad,
    )


def local_row_range(total_tokens: int, sp_group: dist.ProcessGroup | None) -> tuple[SpShardPlan, tuple[int, int] | None]:
    plan = build_sp_shard_plan(total_tokens, sp_group)
    if plan.sp_size <= 1:
        return plan, None
    lo = plan.sp_rank * plan.local_len
    return plan, (lo, lo + plan.local_real_len)


def pad_local_rows(plan: SpShardPlan, *tensors: torch.Tensor) -> list[torch.Tensor]:
    if plan.local_pad <= 0:
        return list(tensors)
    return [torch.cat([t, t[-1:].expand(plan.local_pad, *t.shape[1:])], dim=0) for t in tensors]


def sharded_cu_seqlens(plan: SpShardPlan, device: torch.device) -> tuple[torch.Tensor, int, int]:
    total = plan.sp_size * plan.local_len
    if plan.num_pad == 0:
        return torch.tensor([0, total], dtype=torch.int32, device=device), total, total
    valid = plan.orig_len
    return torch.tensor([0, valid, total], dtype=torch.int32, device=device), max(valid, plan.num_pad), valid


def gather_packed_rows(local: torch.Tensor, plan: SpShardPlan, sp_group: dist.ProcessGroup | None) -> torch.Tensor:
    if plan.sp_size <= 1 or sp_group is None:
        return local[: plan.orig_len]
    gathered = torch.empty((plan.sp_size * plan.local_len, *local.shape[1:]), dtype=local.dtype, device=local.device)
    dist.all_gather_into_tensor(gathered, local.contiguous(), group=sp_group)
    return gathered[: plan.orig_len]


def grid_coords(
    *,
    shape: tuple[int, int, int],
    ref_shape: tuple[int, int, int],
    offset: tuple[int, int, int] = (0, 0, 0),
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    ranges = [torch.arange(size, device=device, dtype=dtype) + off for size, off in zip(shape, offset)]
    grid = torch.meshgrid(*ranges, indexing="ij")
    positions = torch.stack(grid, dim=-1).reshape(-1, 3)
    meta = torch.tensor([*shape, *ref_shape], device=device, dtype=dtype)
    return torch.cat([positions, meta.expand(positions.shape[0], -1)], dim=-1)


def build_layout(
    *,
    video_latent_thw: tuple[int, int, int],
    audio_tokens: int,
    text_tokens: int,
    device: torch.device,
    ref_patch_counts: Sequence[int] = (),
) -> Magi2SegmentLayout:
    video_tokens = math.prod(video_latent_thw)
    base = video_tokens + audio_tokens + text_tokens
    total = base + sum(1 + count for count in ref_patch_counts)

    video_index = torch.arange(video_tokens, device=device)
    audio_index = torch.arange(video_tokens, video_tokens + audio_tokens, device=device)
    text_index = torch.arange(video_tokens + audio_tokens, base, device=device)

    special_positions: list[int] = []
    patch_positions: list[int] = []
    cursor = base
    for count in ref_patch_counts:
        special_positions.append(cursor)
        patch_positions.extend(range(cursor + 1, cursor + 1 + count))
        cursor += 1 + count

    ref_special_index = torch.tensor(special_positions, dtype=torch.long, device=device)
    ref_patch_index = torch.tensor(patch_positions, dtype=torch.long, device=device)

    modality_ids = torch.empty(total, dtype=torch.long, device=device)
    modality_ids[video_index] = MAGI2_MODALITY_VIDEO
    modality_ids[audio_index] = MAGI2_MODALITY_AUDIO
    modality_ids[text_index] = MAGI2_MODALITY_TEXT
    modality_ids[ref_special_index] = MAGI2_MODALITY_TEXT
    modality_ids[ref_patch_index] = MAGI2_MODALITY_VIDEO

    return Magi2SegmentLayout(
        total_tokens=total,
        video_index=video_index,
        audio_index=audio_index,
        text_index=text_index,
        modality_ids=modality_ids,
        video_latent_thw=tuple(video_latent_thw),
        ref_special_index=ref_special_index,
        ref_patch_index=ref_patch_index,
    )


def build_coords(
    *,
    video_latent_shape: tuple[int, int, int],
    audio_tokens: int,
    text_tokens: int,
    device: torch.device,
    ref_latent_hw: Sequence[tuple[int, int]] = (),
    ref_patch_counts: Sequence[int] = (),
) -> torch.Tensor:
    parts = [grid_coords(shape=video_latent_shape, ref_shape=video_latent_shape, device=device)]
    if audio_tokens:
        ref_t = (audio_tokens - 1) // AUDIO_TIME_COMPRESSION + 1
        parts.append(grid_coords(shape=(audio_tokens, 1, 1), ref_shape=(ref_t, 1, 1), device=device))
    parts.append(grid_coords(shape=(text_tokens, 1, 1), ref_shape=(1, 1, 1), offset=(-text_tokens, 0, 0), device=device))
    if ref_latent_hw:
        video_t = video_latent_shape[0]
        for index, tokens in enumerate(ref_patch_counts):
            height, width = ref_latent_hw[index]
            time_offset = video_t + REF_IMAGE_TIME_GAP + index
            parts.append(torch.tensor([[time_offset, -1, -1, 1, height, width, 1, height, width]], device=device, dtype=torch.float32))
            parts.append(grid_coords(shape=(1, height, width), ref_shape=(1, height, width), offset=(time_offset, 0, 0), device=device)[:tokens])
    return torch.cat(parts, dim=0)


def build_timesteps(*, layout: Magi2SegmentLayout, video_t: torch.Tensor, audio_t: torch.Tensor) -> torch.Tensor:
    times = torch.zeros(layout.total_tokens, device=layout.modality_ids.device, dtype=torch.float32)
    times[layout.video_index] = video_t.to(times.dtype)
    if layout.audio_index.numel():
        times[layout.audio_index] = audio_t.to(times.dtype)
    return times


# ---------------------------------------------------------------------------
# Refiner Block-Window Grid & Preview->Refiner Handoff Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Magi2BlockGrid:
    latent_thw: tuple[int, int, int]
    block_thw: tuple[int, int, int]
    radius_thw: tuple[int, int, int]
    num_tail_tokens: int
    num_pad_tokens: int = 0

    @classmethod
    def from_arch_config(
        cls,
        *,
        arch_config: Magi2RefinerArchConfig,
        latent_thw: tuple[int, int, int],
        num_tail_tokens: int,
        num_pad_tokens: int = 0,
    ) -> Magi2BlockGrid:
        return cls(
            latent_thw=latent_thw,
            block_thw=(arch_config.block_t_size, arch_config.block_size, arch_config.block_size),
            radius_thw=(arch_config.block_t_radius, arch_config.block_h_radius, arch_config.block_w_radius),
            num_tail_tokens=num_tail_tokens,
            num_pad_tokens=num_pad_tokens,
        )

    @property
    def num_video_tokens(self) -> int:
        return math.prod(self.latent_thw)

    @property
    def num_valid_tokens(self) -> int:
        return self.num_video_tokens + self.num_tail_tokens

    @property
    def seq_len(self) -> int:
        return self.num_valid_tokens + self.num_pad_tokens

    @property
    def block_grid_thw(self) -> tuple[int, int, int]:
        return tuple(math.ceil(n / b) for n, b in zip(self.latent_thw, self.block_thw))


def _dim_block_sizes(*, dim: int, block: int, device: torch.device) -> torch.Tensor:
    sizes = torch.full((math.ceil(dim / block),), block, dtype=torch.int64, device=device)
    sizes[-1] = dim - block * (sizes.numel() - 1)
    return sizes


def _block_token_counts(*, grid: Magi2BlockGrid, device: torch.device) -> torch.Tensor:
    t_sizes, h_sizes, w_sizes = (_dim_block_sizes(dim=dim, block=block, device=device) for dim, block in zip(grid.latent_thw, grid.block_thw))
    return (t_sizes[:, None, None] * h_sizes[None, :, None] * w_sizes[None, None, :]).flatten()


@functools.lru_cache(maxsize=4)
def cached_block_scan_order(*, grid: Magi2BlockGrid, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    nt, nh, nw = grid.block_grid_thw
    bt, bh, bw = grid.block_thw
    ids = torch.arange(grid.num_video_tokens, dtype=torch.int64, device=device)
    padded = ids.new_full((nt * bt, nh * bh, nw * bw), -1)
    t, h, w = grid.latent_thw
    padded[:t, :h, :w] = ids.view(t, h, w)
    scan = padded.view(nt, bt, nh, bh, nw, bw).permute(0, 2, 4, 1, 3, 5).reshape(-1)
    tail = torch.arange(grid.num_video_tokens, grid.seq_len, dtype=torch.int64, device=device)
    order = torch.cat([scan[scan >= 0], tail])
    restore = torch.empty_like(order)
    restore[order] = torch.arange(order.numel(), dtype=torch.int64, device=device)
    return order, restore


@functools.lru_cache(maxsize=4)
def cached_ffa_ranges(*, grid: Magi2BlockGrid, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    counts = _block_token_counts(grid=grid, device=device)
    starts = F.pad(counts.cumsum(0), (1, 0)).to(torch.int32)
    nt, nh, nw = grid.block_grid_thw
    radius_t, radius_h, radius_w = grid.radius_thw

    ids = torch.arange(nt * nh * nw, dtype=torch.int64, device=device)
    block_t, block_h, block_w = ids // (nh * nw), ids // nw % nh, ids % nw
    offs_t = torch.arange(-radius_t, radius_t + 1, device=device)
    offs_h = torch.arange(-radius_h, radius_h + 1, device=device)

    near_t = block_t[:, None, None] + offs_t[None, :, None]
    near_h = block_h[:, None, None] + offs_h[None, None, :]
    inside = (near_t >= 0) & (near_t < nt) & (near_h >= 0) & (near_h < nh)
    base = (near_t.clamp(0, nt - 1) * nh + near_h.clamp(0, nh - 1)) * nw
    lo = (block_w - radius_w).clamp(min=0)[:, None, None]
    hi = (block_w + radius_w).clamp(max=nw - 1)[:, None, None]

    q_lo = starts[ids][:, None, None].expand_as(base)[inside]
    q_hi = starts[ids + 1][:, None, None].expand_as(base)[inside]
    q_ranges = [torch.stack((q_lo, q_hi), dim=-1)]
    k_ranges = [torch.stack((starts[base + lo][inside], starts[base + hi + 1][inside]), dim=-1)]

    num_video, num_valid = grid.num_video_tokens, grid.num_valid_tokens
    extra = []
    if num_valid > num_video:
        extra.append(((0, num_video), (num_video, num_valid)))
    if grid.seq_len > num_video:
        extra.append(((num_video, grid.seq_len), (0, num_valid)))
    for (q0, q1), (k0, k1) in extra:
        q_ranges.append(torch.tensor([[q0, q1]], dtype=torch.int32, device=device))
        k_ranges.append(torch.tensor([[k0, k1]], dtype=torch.int32, device=device))

    return torch.cat(q_ranges), torch.cat(k_ranges)


def zero_snr_sigmas(*, num_timesteps: int = NUM_TRAIN_TIMESTEPS, device: torch.device | None = None) -> torch.Tensor:
    """Descending ZeroSNR signal coefficients; index 220 selects ~0.8389."""
    betas = torch.linspace(BETA_START**0.5, BETA_END**0.5, num_timesteps, dtype=torch.float64) ** 2
    alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
    sqrt_alphas = alphas_cumprod.sqrt()
    first, last = sqrt_alphas[0].clone(), sqrt_alphas[-1].clone()
    sqrt_alphas = (sqrt_alphas - last) * (first / (first - last))
    return sqrt_alphas.to(device=device, dtype=torch.float32)


def upsample_latent(latent: torch.Tensor, *, height: int, width: int) -> torch.Tensor:
    frames = latent.shape[2]
    return F.interpolate(latent.float(), size=(2 * frames - 1, height, width), mode="trilinear", align_corners=True)


def renoise(latent: torch.Tensor, *, noise: torch.Tensor, sigma_index: int, sigmas: torch.Tensor | None = None) -> torch.Tensor:
    table = sigmas if sigmas is not None else zero_snr_sigmas(device=latent.device)
    sigma = table[sigma_index].to(latent.dtype)
    return sigma * latent + (1.0 - sigma**2).sqrt() * noise
