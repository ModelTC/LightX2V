# SPDX-License-Identifier: Apache-2.0
"""LightX2V PostInfer modules for official MAGI-2 and MAGI-2-preview/Refiner."""

from __future__ import annotations

import torch
import torch.distributed as dist

from lightx2v.models.networks.magi2.arch_config import (
    Magi2ArchConfig,
    Magi2PreviewArchConfig,
    Magi2RefinerArchConfig,
)
from lightx2v.models.networks.magi2.magi2_packing import (
    MAGI2_MODALITY_AUDIO,
    MAGI2_MODALITY_VIDEO,
    Magi2OfficialSequence,
)
from lightx2v.models.networks.magi2.packing import Magi2SegmentLayout, SpShardPlan, gather_packed_rows
from lightx2v.models.networks.magi2.weights.common import apply_modality_rms_norm
from lightx2v.models.networks.magi2.weights.post_weights import Magi2PostWeights, Magi2PreviewPostWeights
from lightx2v_platform.base.global_var import PLATFORM


class Magi2PostInfer:
    """Official MAGI-2 post-adapter inference (unscaled FP32 RMSNorm + linear projections + SP gather)."""

    def __init__(self, config: dict, arch: Magi2ArchConfig, *, sp_group: dist.ProcessGroup | None = None) -> None:
        self.config = config
        self.arch = arch
        self.sp_group = sp_group
        self.out_dim = max(arch.video_in_channels, arch.audio_in_channels)
        self.chunk_size = config.get("token_chunk_size") or (8192 if PLATFORM == "musa" else None)

    @staticmethod
    def _unscaled_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        xf = x.float()
        return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)

    @torch.no_grad()
    def infer(
        self,
        weights: Magi2PostWeights,
        streams: torch.Tensor,
        *,
        seq: Magi2OfficialSequence,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        flat = streams.reshape(streams.shape[0], self.arch.residual_stream_dim)
        local_out = torch.zeros(flat.shape[0], self.out_dim, dtype=torch.float32, device=flat.device)

        v_rows = seq.local_rows[MAGI2_MODALITY_VIDEO]
        chunk = self.chunk_size or len(flat)
        for idx in v_rows.split(chunk) if v_rows.numel() else ():
            normed = self._unscaled_rms_norm(flat.index_select(0, idx))
            local_out[idx, : self.arch.video_in_channels] = weights.final_linear_video.apply(normed)

        a_rows = seq.local_rows[MAGI2_MODALITY_AUDIO]
        if a_rows.numel():
            normed = self._unscaled_rms_norm(flat.index_select(0, a_rows))
            local_out[a_rows, : self.arch.audio_in_channels] = weights.final_linear_audio.apply(normed)

        if self.sp_group is not None and dist.get_world_size(self.sp_group) > 1:
            sp_size = dist.get_world_size(self.sp_group)
            full_out = local_out.new_empty(sp_size * local_out.shape[0], local_out.shape[1])
            dist.all_gather_into_tensor(full_out, local_out.contiguous(), group=self.sp_group)
        else:
            full_out = local_out

        video_v = full_out[: seq.V, : self.arch.video_in_channels].contiguous()
        audio_v = full_out[seq.V : seq.V + seq.A, : self.arch.audio_in_channels].contiguous() if seq.A > 0 else None
        return video_v, audio_v


class Magi2PreviewPostInfer:
    """Legacy MAGI-2-preview & Refiner post-adapter inference."""

    def __init__(
        self,
        config: dict,
        arch: Magi2PreviewArchConfig | Magi2RefinerArchConfig,
        *,
        sp_group: dist.ProcessGroup | None = None,
    ) -> None:
        self.config = config
        self.arch = arch
        self.sp_group = sp_group

    def _project(self, weights: Magi2PreviewPostWeights, rows: torch.Tensor, *, include_audio: bool) -> torch.Tensor:
        rows_f = rows.float()
        v_norm = apply_modality_rms_norm(rows_f, weights.final_norm_video.weight, num_modality=1, out_dtype=torch.float32)
        video = weights.final_linear_video.apply(v_norm)
        if not include_audio:
            return video
        a_norm = apply_modality_rms_norm(rows_f, weights.final_norm_audio.weight, num_modality=1, out_dtype=torch.float32)
        audio = weights.final_linear_audio.apply(a_norm)
        return torch.cat((video, audio), dim=1)

    @torch.no_grad()
    def infer_preview(
        self,
        weights: Magi2PreviewPostWeights,
        streams: torch.Tensor,
        *,
        layout: Magi2SegmentLayout,
        plan: SpShardPlan,
        include_audio: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        flat = streams.reshape(streams.shape[0], self.arch.residual_stream_dim)
        local_proj = self._project(weights, flat, include_audio=include_audio)
        projected = gather_packed_rows(local_proj, plan, self.sp_group)
        num_video = self.arch.video_in_channels
        video = projected[:, :num_video].index_select(0, layout.video_index)
        audio = projected[:, num_video:].index_select(0, layout.audio_index) if (projected.shape[1] > num_video and layout.audio_index.numel()) else None
        return video, audio

    @torch.no_grad()
    def infer_refiner(
        self,
        weights: Magi2PreviewPostWeights,
        rows: torch.Tensor,
        *,
        layout: Magi2SegmentLayout,
        plan: SpShardPlan,
        inverse: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        local_proj = self._project(weights, rows, include_audio=False)
        projected = gather_packed_rows(local_proj, plan, self.sp_group)
        projected = projected.narrow(0, 0, inverse.numel()).index_select(0, inverse)
        video = projected[:, : self.arch.video_in_channels].index_select(0, layout.video_index)
        return video, None
