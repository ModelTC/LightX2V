"""Align the preceding window's video tail with the start of a Ref2AV target."""

from dataclasses import replace

import torch

from lightx2v.models.networks.minimax_h3.packing import unpatchify_video_tokens, video_latent_num_frames
from lightx2v.models.networks.minimax_h3.packing_ref2av import REFERENCE_OVERLAP
from lightx2v.models.schedulers.minimax_h3.scheduler import MiniMaxH3Scheduler, _layout_to_device
from lightx2v_platform.base.global_var import AI_DEVICE

_HISTORY_LATENTS = video_latent_num_frames(REFERENCE_OVERLAP)


class H3ReferenceEditScheduler(MiniMaxH3Scheduler):
    def prepare(self, **kwargs):
        super().prepare(**kwargs)
        layout = self.layout_cpu
        added = len(self.video_latents) - len(layout.video_indices)
        if not added:
            return

        # History is the last visual condition, with no additional Qwen reference.
        v, a = layout.num_condition_video_rows, layout.num_condition_audio_rows
        video, audio = layout.video_indices, layout.audio_indices
        if added != _HISTORY_LATENTS * ((len(video) - v) // self.num_latent_frames):
            raise ValueError("Unexpected H3 reference history shape")
        start = int(audio[a])
        source = video[v : v + added]
        self.layout_cpu = replace(
            layout,
            sequence_length=layout.sequence_length + added,
            position_ids=torch.cat((layout.position_ids[:start], layout.position_ids[source], layout.position_ids[start:])),
            token_tags=torch.cat((layout.token_tags[:start], layout.token_tags[source], layout.token_tags[start:])),
            video_indices=torch.cat((video[:v], torch.arange(start, start + added), video[v:] + added)),
            audio_indices=torch.cat((audio[:a], audio[a:] + added)),
            num_condition_video_rows=v + added,
        )
        self.layout = _layout_to_device(self.layout_cpu, AI_DEVICE)
        self.num_condition_video_rows = self.layout_cpu.num_condition_video_rows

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
