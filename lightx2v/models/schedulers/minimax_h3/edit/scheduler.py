"""Ref2AV schedulers for edits guided on the target video's timeline."""

from dataclasses import replace

import torch

from lightx2v.models.networks.minimax_h3.packing import (
    AUDIO_CHANNELS,
    CANVAS_MULTIPLE,
    FRAMES_PER_CHUNK,
    KEYFRAME_NOISE_AUG,
    LATENTS_PER_CHUNK,
    audio_latent_num_frames,
    patchify_video_latents,
    unpatchify_video_tokens,
    video_latent_num_frames,
)
from lightx2v.models.networks.minimax_h3.packing_ref2av import REFERENCE_OVERLAP
from lightx2v.models.schedulers.minimax_h3.scheduler import MiniMaxH3Scheduler, _layout_to_device
from lightx2v_platform.base.global_var import AI_DEVICE

WINDOW_FRAMES = FRAMES_PER_CHUNK + LATENTS_PER_CHUNK


def _insert_row_indices(indices, start, guide_indices, added):
    split = int(torch.searchsorted(indices, start))
    return torch.cat((indices[:split], guide_indices, indices[split:] + added))


class _GuideScheduler(MiniMaxH3Scheduler):
    def insert_guides(self, start, video, audio):
        """Give guide rows the positions and modality tags of their source rows in the target."""
        layout = self.layout_cpu
        sources = torch.cat((video, audio))
        added = len(sources)
        guide = torch.arange(start, start + added)
        self.layout_cpu = replace(
            layout,
            sequence_length=layout.sequence_length + added,
            position_ids=torch.cat((layout.position_ids[:start], layout.position_ids[sources], layout.position_ids[start:])),
            token_tags=torch.cat((layout.token_tags[:start], layout.token_tags[sources], layout.token_tags[start:])),
            video_indices=_insert_row_indices(layout.video_indices, start, guide[: len(video)], added),
            audio_indices=_insert_row_indices(layout.audio_indices, start, guide[len(video) :], added),
            num_condition_video_rows=layout.num_condition_video_rows + len(video),
            num_condition_audio_rows=layout.num_condition_audio_rows + len(audio),
        )
        self.layout = _layout_to_device(self.layout_cpu, AI_DEVICE)
        self.num_condition_video_rows = self.layout.num_condition_video_rows
        self.num_condition_audio_rows = self.layout.num_condition_audio_rows


_HISTORY_LATENTS = video_latent_num_frames(REFERENCE_OVERLAP)


class H3ReferenceEditScheduler(_GuideScheduler):
    """Anchor the previous window's tail at the start of the next target."""

    def prepare(self, **kwargs):
        super().prepare(**kwargs)
        layout = self.layout_cpu
        # History is encoded as an extra condition, without another prompt reference.
        added = len(self.video_latents) - len(layout.video_indices)
        if added:
            video = layout.video_indices[layout.num_condition_video_rows :]
            audio = layout.audio_indices[layout.num_condition_audio_rows :]
            if added != _HISTORY_LATENTS * (len(video) // self.num_latent_frames):
                raise ValueError("Unexpected H3 reference history shape")
            self.insert_guides(int(audio[0]), video[:added], audio[:0])

    def video_tail(self):
        rows = (len(self.video_latents) - self.num_condition_video_rows) // self.num_latent_frames
        tail = unpatchify_video_tokens(
            self.video_latents[-_HISTORY_LATENTS * rows :],
            _HISTORY_LATENTS,
            self.latent_height,
            self.latent_width,
            channels=int(self.config.get("in_channels", 24)),
            patch_size=tuple(self.config["patch_size"]),
        )
        return tail.detach().clone()


class H3HeadSwapScheduler(_GuideScheduler):
    """Use H3's configured flow schedules with clean guide and portrait rows."""

    def prepare(self, *, seed, condition_video_latents, **kwargs):
        super().prepare(seed=seed, **kwargs)
        # Comfy draws target noise video-first, channel-major, then restarts
        # the seed independently for each patchified visual condition.
        patch_size = tuple(self.config["patch_size"])
        conditions = []
        for latent in condition_video_latents:
            rows = patchify_video_latents(latent.float(), patch_size).to(AI_DEVICE)
            noise = torch.randn(rows.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float32).to(AI_DEVICE)
            conditions.append(KEYFRAME_NOISE_AUG * rows + (1 - KEYFRAME_NOISE_AUG) * noise)
        self.video_latents = torch.cat([*conditions, self.video_latents])
        layout = self.layout_cpu
        # Place guide rows before the identity portrait, aligned with the target.
        self.insert_guides(len(layout.text_indices), layout.video_indices[layout.num_condition_video_rows :], layout.audio_indices)
        target = self.audio_latents[self.num_condition_audio_rows :]
        # The reference sampler draws packed [B,C,2,T] before channel-major patchification.
        self.audio_latents[self.num_condition_audio_rows :] = target.reshape(-1, 2, self.num_audio_latents).permute(1, 2, 0).reshape_as(target).contiguous()


class H3PersonRemovalScheduler(_GuideScheduler):
    @staticmethod
    def _validate_geometry(num_frames, height, width):
        if num_frames != WINDOW_FRAMES or min(height, width) <= 0 or height % CANVAS_MULTIPLE or width % CANVAS_MULTIPLE:
            raise ValueError(f"Person removal needs {WINDOW_FRAMES}-frame windows and height/width divisible by {CANVAS_MULTIPLE}, got {num_frames}x{height}x{width}")

    def prepare(self, *, references, **kwargs):
        super().prepare(references=references, **kwargs)
        layout = self.layout_cpu
        video = layout.video_indices[layout.num_condition_video_rows :]
        audio = layout.audio_indices[layout.num_condition_audio_rows :]
        guide_video, guide_audio = video, audio[:0]
        if references:
            boundary_video = video.reshape(self.num_latent_frames, -1)[0]
            guide_video = torch.cat((boundary_video, video))
            guide_audio = audio.reshape(AUDIO_CHANNELS, -1)[:, : audio_latent_num_frames(1)].flatten()
        # The generated history stays before the boundary and the green guide.
        self.insert_guides(int(audio[0]), guide_video, guide_audio)
