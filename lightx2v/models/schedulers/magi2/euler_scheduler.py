# SPDX-License-Identifier: Apache-2.0
"""Official MAGI-2 dual-shift Euler scheduler (no CFG) with first-frame hold and deterministic CPU noise."""

from __future__ import annotations

import hashlib

import torch

from lightx2v.models.networks.magi2.magi2_packing import flatten_video_tokens
from lightx2v.models.schedulers.scheduler import BaseScheduler
from lightx2v.utils.request_defaults import get_input_value


def sample_noise(shape: tuple[int, ...], *, seed: int, stream: str, device: torch.device) -> torch.Tensor:
    """FP32 standard normal noise drawn on CPU from a deterministic per-stream SHA-256 seed."""
    digest = hashlib.sha256(f"{int(seed)}:{stream}".encode()).digest()
    generator = torch.Generator("cpu").manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))
    return torch.randn(shape, generator=generator, dtype=torch.float32).to(device)


def shifted_schedule(steps: int, shift: float) -> torch.Tensor:
    """Shifted flow-matching schedule from 1.0 down to 0.0 (length `steps + 1`)."""
    t = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    return shift * t / (1.0 + (shift - 1.0) * t)


class Magi2EulerScheduler(BaseScheduler):
    """Manage official MAGI-2 Euler denoising states with independent video/audio shifts and first-frame hold."""

    def __init__(self, config: dict) -> None:
        super().__init__({**config, "infer_steps": int(get_input_value(config, "infer_steps", 16))})
        self.default_video_shift = float(get_input_value(config, "video_shift", 7.0))
        self.default_audio_shift = float(get_input_value(config, "audio_shift", 3.0))

        self.video_latents: torch.Tensor | None = None  # [T*H*W, C] fp32
        self.audio_latents: torch.Tensor | None = None  # [A, 64] fp32
        self.first_frame_tokens: torch.Tensor | None = None  # [H*W, C] fp32
        self.video_grid: tuple[int, int, int] | None = None
        self.video_ts: torch.Tensor | None = None
        self.audio_ts: torch.Tensor | None = None
        self.num_steps: int = 0

    def clear(self) -> None:
        super().clear()
        self.video_latents = None
        self.audio_latents = None
        self.first_frame_tokens = None
        self.video_grid = None
        self.video_ts = None
        self.audio_ts = None
        self.num_steps = 0

    def _hold_first_frame(self) -> None:
        if self.first_frame_tokens is not None and self.video_latents is not None:
            hw = self.first_frame_tokens.shape[0]
            self.video_latents = torch.cat([self.first_frame_tokens.to(self.video_latents), self.video_latents[hw:]], dim=0)

    def init_request(
        self,
        *,
        num_steps: int,
        video_thw: tuple[int, int, int],
        video_channels: int,
        audio_tokens: int,
        audio_dim: int,
        device: torch.device,
        seed: int,
        video_shift: float | None = None,
        audio_shift: float | None = None,
        first_frame_latent: torch.Tensor | None = None,
    ) -> None:
        self.num_steps = int(num_steps)
        self.video_grid = tuple(video_thw)
        v_shift = self.default_video_shift if video_shift is None else float(video_shift)
        a_shift = self.default_audio_shift if audio_shift is None else float(audio_shift)

        video_5d = sample_noise((1, video_channels, *video_thw), seed=seed, stream="base_video", device=device)[0]
        self.video_latents = flatten_video_tokens(video_5d).contiguous()
        if audio_tokens > 0:
            self.audio_latents = sample_noise((1, audio_tokens, audio_dim), seed=seed, stream="base_audio", device=device)[0].contiguous()
        else:
            self.audio_latents = None

        if first_frame_latent is not None:
            self.first_frame_tokens = flatten_video_tokens(first_frame_latent.to(device=device, dtype=torch.float32)).contiguous()
        else:
            self.first_frame_tokens = None

        self.video_ts = shifted_schedule(self.num_steps, v_shift)
        self.audio_ts = shifted_schedule(self.num_steps, a_shift)
        self._hold_first_frame()

    def prepare_step(self, step_idx: int) -> tuple[torch.Tensor, float]:
        """Hold clean first frame and return `(video_t_per_frame [T], audio_t)` for step `step_idx`."""
        assert self.video_grid is not None and self.video_ts is not None and self.audio_ts is not None
        self._hold_first_frame()
        t_frames = self.video_grid[0]
        video_t = self.video_ts[step_idx].repeat(t_frames)
        if self.first_frame_tokens is not None:
            video_t[0] = 0.0
        return video_t, float(self.audio_ts[step_idx])

    def step(
        self,
        step_idx: int,
        pred_video: torch.Tensor,
        pred_audio: torch.Tensor | None = None,
    ) -> None:
        assert self.video_latents is not None and self.video_ts is not None and self.audio_ts is not None
        dt_v = (self.video_ts[step_idx] - self.video_ts[step_idx + 1]).to(self.video_latents.device)
        self.video_latents = self.video_latents - pred_video * dt_v
        self._hold_first_frame()
        if pred_audio is not None and self.audio_latents is not None:
            dt_a = (self.audio_ts[step_idx] - self.audio_ts[step_idx + 1]).to(self.audio_latents.device)
            self.audio_latents = self.audio_latents - pred_audio * dt_a
