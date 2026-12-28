# SPDX-License-Identifier: Apache-2.0
"""LightX2V PreInfer modules for official MAGI-2 and MAGI-2-preview/Refiner."""

from __future__ import annotations

import math

import torch
import torch.distributed as dist
from torch.utils.weak import WeakTensorKeyDictionary

from lightx2v.models.networks.magi2.arch_config import (
    Magi2ArchConfig,
    Magi2PreviewArchConfig,
    Magi2RefinerArchConfig,
)
from lightx2v.models.networks.magi2.infer.module_io import (
    Magi2PreInferOut,
    Magi2PreviewPreInferOut,
    Magi2RefinerPreInferOut,
)
from lightx2v.models.networks.magi2.magi2_packing import (
    MAGI2_MODALITY_AUDIO,
    MAGI2_MODALITY_TEXT,
    MAGI2_MODALITY_VIDEO,
    Magi2OfficialSequence,
)
from lightx2v.models.networks.magi2.packing import (
    SEQ_BUCKET,
    Magi2BlockGrid,
    Magi2SegmentLayout,
    cached_block_scan_order,
    cached_ffa_ranges,
    local_row_range,
    pad_local_rows,
)
from lightx2v.models.networks.magi2.weights.pre_weights import Magi2PreWeights, Magi2PreviewPreWeights

_LOCAL_ROWS_CACHE = WeakTensorKeyDictionary()


def freq_bands(num_bands: int, temperature: float = 10000.0) -> torch.Tensor:
    exp = torch.arange(num_bands, dtype=torch.float32) / num_bands
    return 1.0 / (temperature**exp)


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    half = dim // 2
    position = position.float()
    div = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=position.device) / half)
    angles = position.unsqueeze(-1) * div.unsqueeze(0)
    return torch.cat((angles.cos(), angles.sin()), dim=-1)


def _local_rows(index: torch.Tensor, lo: int, hi: int) -> tuple[torch.Tensor, torch.Tensor]:
    cached = _LOCAL_ROWS_CACHE.get(index)
    if cached is not None and cached[0] == (lo, hi):
        return cached[1]
    keep = ((index >= lo) & (index < hi)).nonzero().flatten()
    rows = (keep, index.index_select(0, keep) - lo)
    _LOCAL_ROWS_CACHE[index] = ((lo, hi), rows)
    return rows


class Magi2PreInfer:
    """Official MAGI-2 pre-adapter inference (FP32 modality embedders + time splice + 4-axis Fourier RoPE)."""

    def __init__(self, config: dict, arch: Magi2ArchConfig, *, param_dtype: torch.dtype = torch.bfloat16) -> None:
        self.config = config
        self.arch = arch
        self.param_dtype = param_dtype
        self.width = arch.residual_stream_dim
        self.video_in_channels = arch.video_in_channels
        self.audio_in_channels = arch.audio_in_channels
        self.multimodal_rope = arch.use_multimodal_rope
        self._bands_cpu = freq_bands(arch.rope_head_dim // 8)
        self._bands_by_device: dict[torch.device, torch.Tensor] = {}

    def _rope(self, coords: torch.Tensor) -> torch.Tensor:
        bands = self._bands_by_device.get(coords.device)
        if bands is None:
            bands = self._bands_cpu.to(coords.device)
            self._bands_by_device[coords.device] = bands
        first = 1 if self.multimodal_rope else 0
        thw = coords[:, first : first + 3]
        sizes = coords[:, first + 3 : first + 6]
        refs = coords[:, first + 6 : first + 9]
        scales = (refs - 1.0) / (sizes - 1.0)
        scales = torch.where((refs == 1.0) & (sizes == 1.0), torch.ones_like(scales), scales)
        centers = (sizes - 1.0) / 2.0
        centers = torch.cat([torch.zeros_like(centers[:, :1]), centers[:, 1:]], dim=1)
        pos = (thw - centers) * scales
        if self.multimodal_rope:
            pos = torch.cat([coords[:, :1], pos], dim=-1)
        proj = pos.unsqueeze(-1) * bands
        return torch.cat((proj.sin(), proj.cos()), dim=1).flatten(1)

    @torch.no_grad()
    def infer(
        self,
        weights: Magi2PreWeights,
        *,
        seq: Magi2OfficialSequence,
        video_tokens: torch.Tensor,
        video_t_per_frame: torch.Tensor,
        audio_tokens: torch.Tensor | None,
        audio_t: float,
    ) -> Magi2PreInferOut:
        x_local, time_features_local = seq.build_local_step_inputs(
            video_tokens=video_tokens,
            video_t_per_frame=video_t_per_frame,
            audio_tokens=audio_tokens,
            audio_t=audio_t,
        )
        modality = seq.local_modality
        rows = torch.zeros(x_local.shape[0], self.width, dtype=self.param_dtype, device=x_local.device)

        v_rows = seq.local_rows[MAGI2_MODALITY_VIDEO]
        # Keep the FP32 projection local to each chunk. The residual stream is BF16.
        chunk = self.config.get("token_chunk_size") or len(rows)
        for idx in v_rows.split(chunk) if v_rows.numel() else ():
            rows[idx] = weights.video_embedder.apply(x_local.index_select(0, idx)[:, : self.video_in_channels].float()).to(rows.dtype)

        a_rows = seq.local_rows[MAGI2_MODALITY_AUDIO]
        if a_rows.numel():
            rows[a_rows] = weights.audio_embedder.apply(x_local.index_select(0, a_rows)[:, : self.audio_in_channels].float()).to(rows.dtype)

        t_rows = seq.local_rows[MAGI2_MODALITY_TEXT]
        if t_rows.numel():
            rows[t_rows] = weights.text_embedder.apply(seq.local_text.float()).to(rows.dtype)

        rows[:, : time_features_local.shape[1]] = time_features_local.float()
        streams = rows.reshape(rows.shape[0], self.arch.num_stream, self.arch.hidden_size)
        rope = self._rope(seq.local_coords)
        if self.config.get("attn_type") == "sage_attn2_sparse" and seq.sparse_blocks is None:
            from lightx2v_kernel.nvidia.triton.sage_attn2_sparse import protected_blocks

            seq.sparse_blocks = protected_blocks(seq.segment_lengths, self.config.get("sage2_sparsity", 0.8), seq.device)
        return Magi2PreInferOut(streams=streams, rope=rope, modality_ids=modality, used_tokens=seq.valid, sparse_blocks=seq.sparse_blocks)


class Magi2PreviewPreInfer:
    """Legacy MAGI-2-preview & Refiner pre-adapter inference."""

    def __init__(
        self,
        config: dict,
        arch: Magi2PreviewArchConfig | Magi2RefinerArchConfig,
        *,
        sp_group: dist.ProcessGroup | None = None,
        param_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.config = config
        self.arch = arch
        self.sp_group = sp_group
        self.param_dtype = param_dtype
        self.stream_dim = arch.residual_stream_dim
        self.time_channel_dim = arch.time_channel_dim

    @staticmethod
    def _rope(coords: torch.Tensor, bands: torch.Tensor) -> torch.Tensor:
        positions = coords[:, 0:3]
        sizes = coords[:, 3:6]
        refs = coords[:, 6:9]
        scales = (refs - 1) / (sizes - 1)
        scales = torch.where((refs == 1) & (sizes == 1), torch.ones_like(scales), scales)
        centers = (sizes - 1) / 2
        centers = torch.cat([torch.zeros_like(centers[:, :1]), centers[:, 1:]], dim=1)
        proj = (positions - centers).unsqueeze(-1) * scales.unsqueeze(-1) * bands
        return torch.cat((proj.sin(), proj.cos()), dim=1).flatten(1)

    @torch.no_grad()
    def infer_preview(
        self,
        weights: Magi2PreviewPreWeights,
        *,
        video_latents: torch.Tensor,
        audio_latents: torch.Tensor | None,
        text_embeds: torch.Tensor,
        layout: Magi2SegmentLayout,
        coords: torch.Tensor,
        timestep: torch.Tensor,
        ref_patches: torch.Tensor | None = None,
        ref_special: torch.Tensor | None = None,
    ) -> Magi2PreviewPreInferOut:
        plan, row_range = local_row_range(layout.total_tokens, self.sp_group)
        lo, hi = row_range or (0, layout.total_tokens)
        rows = torch.zeros(hi - lo, self.stream_dim, device=video_latents.device, dtype=torch.float32)

        def embed(index, inputs, embedder):
            if row_range is not None:
                keep, local_idx = _local_rows(index, lo, hi)
                if keep.numel() == 0:
                    return
                inputs = inputs.index_select(0, keep)
                rows.index_copy_(0, local_idx, embedder.apply(inputs.float()))
            else:
                rows.index_copy_(0, index, embedder.apply(inputs.float()))

        embed(layout.video_index, video_latents, weights.video_embedder)
        embed(layout.text_index, text_embeds, weights.text_embedder)
        if audio_latents is not None and layout.audio_index.numel():
            embed(layout.audio_index, audio_latents, weights.audio_embedder)
        if ref_special is not None and layout.ref_special_index.numel():
            embed(layout.ref_special_index, ref_special, weights.text_embedder)
        if ref_patches is not None and layout.ref_patch_index.numel():
            embed(layout.ref_patch_index, ref_patches, weights.video_embedder)

        if self.time_channel_dim:
            time_embed = sinusoidal_embedding_1d(self.time_channel_dim, timestep[lo:hi])
            rows[:, : self.time_channel_dim] = time_embed.to(rows.dtype)

        rope = self._rope(coords[lo:hi], weights.rope_bands.tensor)
        modality_ids = layout.modality_ids[lo:hi]
        rows, rope, modality_ids = pad_local_rows(plan, rows, rope, modality_ids)
        streams = rows.to(self.param_dtype).reshape(rows.shape[0], self.arch.num_stream, self.arch.hidden_size)
        return Magi2PreviewPreInferOut(
            streams=streams,
            rope=rope,
            modality_ids=modality_ids,
            used_tokens=layout.total_tokens,
            plan=plan,
        )

    @torch.no_grad()
    def infer_refiner(
        self,
        weights: Magi2PreviewPreWeights,
        *,
        video_latents: torch.Tensor,
        text_embeds: torch.Tensor,
        layout: Magi2SegmentLayout,
        coords: torch.Tensor,
    ) -> Magi2RefinerPreInferOut:
        num_tail = int(layout.text_index.numel())
        total = math.prod(layout.video_latent_thw) + num_tail
        padded_total = math.ceil(total / SEQ_BUCKET) * SEQ_BUCKET
        num_bucket_pad = padded_total - total

        grid0 = Magi2BlockGrid.from_arch_config(arch_config=self.arch, latent_thw=layout.video_latent_thw, num_tail_tokens=num_tail)
        order, inverse = cached_block_scan_order(grid=grid0, device=video_latents.device)
        plan, row_range = local_row_range(padded_total, self.sp_group)
        lo = row_range[0] if row_range is not None else 0
        idx_pos = torch.arange(lo, lo + plan.local_len, device=video_latents.device, dtype=torch.long)
        orig_indices = order.index_select(0, idx_pos.clamp(max=order.numel() - 1))

        rows = torch.zeros(orig_indices.numel(), self.stream_dim, device=video_latents.device, dtype=torch.float32)
        video_tokens = int(layout.video_index.numel())
        audio_tokens = int(layout.audio_index.numel())
        text_tokens = int(layout.text_index.numel())

        v_mask = orig_indices < video_tokens
        if bool(v_mask.any()):
            pos = v_mask.nonzero().flatten()
            rows.index_copy_(0, pos, weights.video_embedder.apply(video_latents.index_select(0, orig_indices.index_select(0, pos)).float()))
        t_start = video_tokens + audio_tokens
        t_end = t_start + text_tokens
        t_mask = (orig_indices >= t_start) & (orig_indices < t_end)
        if bool(t_mask.any()):
            pos = t_mask.nonzero().flatten()
            rows.index_copy_(0, pos, weights.text_embedder.apply(text_embeds.index_select(0, orig_indices.index_select(0, pos) - t_start).float()))

        rope = self._rope(coords.index_select(0, orig_indices), weights.rope_bands.tensor)
        modality_ids = layout.modality_ids.index_select(0, orig_indices)
        rows = rows.to(self.param_dtype)

        grid = Magi2BlockGrid.from_arch_config(
            arch_config=self.arch,
            latent_thw=layout.video_latent_thw,
            num_tail_tokens=num_tail,
            num_pad_tokens=num_bucket_pad + plan.num_pad,
        )
        q_ranges, k_ranges = cached_ffa_ranges(grid=grid, device=rows.device)
        return Magi2RefinerPreInferOut(
            rows=rows,
            rope=rope,
            modality_ids=modality_ids,
            q_ranges=q_ranges,
            k_ranges=k_ranges,
            plan=plan,
            inverse=inverse,
        )
