# SPDX-License-Identifier: Apache-2.0
"""Dual Flow-UniPC scheduler and skimmed-CFG guidance for MAGI-2 Preview & Refiner."""

from __future__ import annotations

import torch

from lightx2v.common.request import get_input_value
from lightx2v.models.networks.magi2.packing import renoise, upsample_latent
from lightx2v.models.schedulers.scheduler import BaseScheduler
from lightx2v.models.schedulers.wan.s2v.fm_solvers_unipc import FlowUniPCMultistepScheduler


def build_flow_unipc_scheduler(*, shift: float, steps: int, device: torch.device) -> FlowUniPCMultistepScheduler:
    """Pass shift only to set_timesteps so sigmas are not double-shifted."""
    scheduler = FlowUniPCMultistepScheduler()
    scheduler.set_timesteps(steps, device=device, shift=shift)
    return scheduler


def skimming_mask(*, latent: torch.Tensor, cond: torch.Tensor, uncond: torch.Tensor, guidance_scale: float) -> torch.Tensor:
    latent = latent.to(device=cond.device, dtype=cond.dtype)
    guided = (latent - uncond) + guidance_scale * ((latent - cond) - (latent - uncond))
    denoised = latent - guided
    matching_pred_signs = (cond - uncond).sign() == cond.sign()
    matching_diff_after = cond.sign() == (cond * guidance_scale - uncond * (guidance_scale - 1)).sign()
    deviation_influence = denoised.sign() == (denoised - latent).sign()
    return matching_pred_signs & matching_diff_after & deviation_influence


def skimmed_uncond(
    *,
    latent: torch.Tensor,
    cond: torch.Tensor,
    uncond: torch.Tensor,
    guidance_scale: float,
    skimmed_scale: float,
) -> torch.Tensor:
    if guidance_scale <= 1.0 or not bool(uncond.any()):
        return uncond
    fallback_weight = (skimmed_scale - 1.0) / (guidance_scale - 1.0)
    mask = skimming_mask(latent=latent, cond=cond, uncond=uncond, guidance_scale=guidance_scale)
    uncond = torch.where(mask, torch.lerp(cond, uncond, fallback_weight), uncond)
    mask = skimming_mask(latent=latent, cond=uncond, uncond=cond, guidance_scale=guidance_scale)
    return torch.where(mask, torch.lerp(cond, uncond, fallback_weight), uncond)


def apply_guidance(
    *,
    latent: torch.Tensor,
    cond: torch.Tensor,
    uncond: torch.Tensor,
    guidance_scale: float,
    skimmed_scale: float | None = None,
) -> torch.Tensor:
    if skimmed_scale is not None:
        uncond = skimmed_uncond(
            latent=latent,
            cond=cond,
            uncond=uncond,
            guidance_scale=guidance_scale,
            skimmed_scale=skimmed_scale,
        )
    return uncond + guidance_scale * (cond - uncond)


class Magi2Scheduler(BaseScheduler):
    """Manage Stage 1 (Preview AV) and Stage 2 (Refiner V) latent states and UniPC solvers."""

    def __init__(self, config: dict) -> None:
        base_cfg = {
            **config,
            "infer_steps": get_input_value(config, "infer_steps", 100),
        }
        super().__init__(base_cfg)
        self.preview_flow_shift = float(config.get("preview_flow_shift", 7.0))
        self.refiner_flow_shift = float(config.get("refiner_flow_shift", 5.0))
        self.refiner_renoise_index = int(config.get("refiner_renoise_index", 220))

        self.generator: torch.Generator | None = None
        self.video_scheduler: FlowUniPCMultistepScheduler | None = None
        self.audio_scheduler: FlowUniPCMultistepScheduler | None = None

        self.video_latents: torch.Tensor | None = None
        self.audio_latents: torch.Tensor | None = None
        self.preview_audio_latents: torch.Tensor | None = None
        self.preview_grid: tuple[int, int, int] | None = None
        self.active_grid: tuple[int, int, int] | None = None
        self.timesteps: torch.Tensor | None = None

    def clear(self) -> None:
        super().clear()
        self.generator = None
        self.video_scheduler = None
        self.audio_scheduler = None
        self.video_latents = None
        self.audio_latents = None
        self.preview_audio_latents = None
        self.preview_grid = None
        self.active_grid = None
        self.timesteps = None

    def init_preview(
        self,
        *,
        num_steps: int,
        preview_thw: tuple[int, int, int],
        video_channels: int,
        audio_tokens: int,
        audio_dim: int,
        device: torch.device,
        seed: int,
    ) -> None:
        self.generator = torch.Generator(device=device).manual_seed(int(seed))
        self.preview_grid = tuple(preview_thw)
        self.active_grid = tuple(preview_thw)
        t_lat, h_lat, w_lat = preview_thw
        self.video_latents = torch.randn(
            t_lat * h_lat * w_lat,
            video_channels,
            device=device,
            dtype=torch.float32,
            generator=self.generator,
        )
        if audio_tokens > 0:
            self.audio_latents = torch.randn(
                audio_tokens,
                audio_dim,
                device=device,
                dtype=torch.float32,
                generator=self.generator,
            )
        else:
            self.audio_latents = None
        self.preview_audio_latents = None

        self.video_scheduler = build_flow_unipc_scheduler(shift=self.preview_flow_shift, steps=num_steps, device=device)
        self.timesteps = self.video_scheduler.timesteps
        self.audio_scheduler = build_flow_unipc_scheduler(shift=self.preview_flow_shift, steps=num_steps, device=device) if audio_tokens > 0 else None

    def prepare_refiner_handoff(
        self,
        *,
        target_thw: tuple[int, int, int],
        num_steps: int,
        device: torch.device,
    ) -> None:
        assert self.video_latents is not None and self.preview_grid is not None
        t0, h0, w0 = self.preview_grid
        t1, h1, w1 = target_thw
        channels = self.video_latents.shape[1]

        preview_grid_5d = self.video_latents.reshape(t0, h0, w0, channels).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
        upsampled = upsample_latent(preview_grid_5d, height=h1, width=w1)
        if upsampled.shape[2] != t1:
            raise ValueError(f"Refiner temporal grid {t1} mismatches upsampled preview {upsampled.shape[2]}")
        noise = torch.randn(upsampled.shape, device=device, dtype=torch.float32, generator=self.generator)
        renoised = renoise(upsampled, noise=noise, sigma_index=self.refiner_renoise_index)

        self.video_latents = renoised.squeeze(0).permute(1, 2, 3, 0).reshape(t1 * h1 * w1, channels).contiguous()
        self.preview_audio_latents = self.audio_latents
        self.audio_latents = None
        self.active_grid = tuple(target_thw)

        self.video_scheduler = build_flow_unipc_scheduler(shift=self.refiner_flow_shift, steps=num_steps, device=device)
        self.timesteps = self.video_scheduler.timesteps
        self.audio_scheduler = None

    def step(
        self,
        timestep: torch.Tensor,
        pred_video: torch.Tensor,
        pred_audio: torch.Tensor | None = None,
    ) -> None:
        assert self.video_scheduler is not None and self.video_latents is not None
        self.video_latents = self.video_scheduler.step(pred_video, timestep, self.video_latents, return_dict=False)[0]
        if pred_audio is not None and self.audio_scheduler is not None and self.audio_latents is not None:
            self.audio_latents = self.audio_scheduler.step(pred_audio, timestep, self.audio_latents, return_dict=False)[0]
