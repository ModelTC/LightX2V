import math
from dataclasses import replace

import torch
from loguru import logger

from lightx2v.models.networks.minimax_h3.packing import (
    AUDIO_CHANNELS,
    KEYFRAME_NOISE_AUG,
    MiniMaxH3PackedSequence,
    audio_latent_num_frames,
    build_packed_sequence,
    build_row_timesteps,
    patchify_video_latents,
    validate_t2av_geometry,
    video_latent_num_frames,
)
from lightx2v.models.networks.minimax_h3.packing_ref2av import build_ref2av_packed_sequence
from lightx2v.models.schedulers.minimax_h3.resampling import flow_predict_clean, flow_renoise, validate_draft_steps, validate_resample_start_step, validate_source_latents
from lightx2v.models.schedulers.scheduler import BaseScheduler
from lightx2v_platform.base.global_var import AI_DEVICE


def _make_schedule(infer_steps: int, shift: float, device, distilled_sigma_values=None) -> tuple[torch.Tensor, torch.Tensor]:
    if infer_steps < 1:
        raise ValueError(f"MiniMax-H3 infer_steps must be at least 1, got {infer_steps}")
    if not math.isfinite(shift) or shift <= 0:
        raise ValueError("MiniMax-H3 flow shifts must be finite and positive")
    if distilled_sigma_values is None:
        base = torch.linspace(1.0, 0.0, infer_steps + 1, dtype=torch.float32, device="cpu")
    else:
        # Pika shifts its unshifted knots in FP64, then stores FP32 sigmas.
        base = torch.tensor(distilled_sigma_values, dtype=torch.float64, device="cpu")
        if base.ndim != 1 or base.numel() != infer_steps + 1:
            raise ValueError("distilled_sigma_values must contain infer_steps + 1 nodes")
        if not torch.isfinite(base).all() or base[0] != 1 or base[-1] != 0 or not torch.all(base[:-1] > base[1:]):
            raise ValueError("distilled_sigma_values must strictly descend from 1 to 0")
    sigmas = shift * base / (1.0 + (shift - 1.0) * base)
    sigmas = sigmas.float().to(device)
    if not torch.all(sigmas[:-1] > sigmas[1:]):
        raise ValueError("MiniMax-H3 sigmas collapse after shifting to FP32")
    return sigmas, 1.0 - sigmas[:-1]


def _layout_to_device(layout: MiniMaxH3PackedSequence, device) -> MiniMaxH3PackedSequence:
    return replace(
        layout,
        position_ids=layout.position_ids.to(device=device, dtype=torch.float32),
        token_tags=layout.token_tags.to(device),
        video_indices=layout.video_indices.to(device),
        audio_indices=layout.audio_indices.to(device),
        text_indices=layout.text_indices.to(device),
    )


class MiniMaxH3Scheduler(BaseScheduler):
    """Two synchronized MiniMax-H3 data-ward rectified-flow schedules."""

    _validate_geometry = staticmethod(validate_t2av_geometry)

    def __init__(self, config):
        super().__init__(config)
        infer_steps = int(config["infer_steps"])
        self.video_shift = float(config.get("video_flow_shift", 12.0))
        self.audio_shift = float(config.get("audio_flow_shift", 3.0))
        self.scheduler_type = config.get("scheduler_type", "reference_blend")
        if self.scheduler_type not in {"reference_blend", "euler", "lcm"}:
            raise ValueError(f"Unknown MiniMax-H3 scheduler_type: {self.scheduler_type!r}")
        sigmas = config.get("distilled_sigma_values")
        if self.scheduler_type == "lcm" and sigmas is None:
            raise ValueError("MiniMax-H3 lcm requires distilled_sigma_values")
        self.video_sigmas, self.video_timesteps = _make_schedule(infer_steps, self.video_shift, AI_DEVICE, sigmas)
        self.audio_sigmas, self.audio_timesteps = _make_schedule(infer_steps, self.audio_shift, AI_DEVICE, sigmas)
        if self.video_timesteps.numel() != self.audio_timesteps.numel():
            raise ValueError("video and audio schedules collapsed to different step counts")
        self.infer_steps = int(self.video_timesteps.numel())
        self.start_step_index = 0
        self.draft_steps = None
        self.is_warmup_step = False
        self.video_latents = None
        self.audio_latents = None
        self.video_noise_pred = None
        self.audio_noise_pred = None
        self.layout = None
        self.layout_cpu = None

    def prepare(
        self,
        seed: int,
        num_frames: int,
        height: int,
        width: int,
        text_token_tags: torch.Tensor,
        *,
        keyframe_anchors: tuple[str, ...] = (),
        condition_video_latents: list[torch.Tensor] | None = None,
        condition_audio_latents: list[torch.Tensor] | None = None,
        target_audio_latents: torch.Tensor | None = None,
        references=None,
        source_video_latents: torch.Tensor | None = None,
        source_audio_latents: torch.Tensor | None = None,
        resample_start_step: int = 1,
        draft_steps: int | None = None,
    ):
        self._validate_geometry(num_frames, height, width)
        latent_frames = video_latent_num_frames(num_frames)
        latent_height = height // int(self.config.get("vae_spatial_scale_factor", 16))
        latent_width = width // int(self.config.get("vae_spatial_scale_factor", 16))
        num_audio_latents = audio_latent_num_frames(num_frames)
        patch_size = tuple(self.config.get("patch_size", (1, 2, 2)))
        self.start_step_index = 0
        self.draft_steps = validate_draft_steps(draft_steps, self.infer_steps)
        if self.draft_steps is not None and (source_video_latents is not None or source_audio_latents is not None):
            raise ValueError("MiniMax-H3 draft_steps cannot be combined with regeneration source latents")
        if (source_video_latents is None) != (source_audio_latents is None):
            raise ValueError("MiniMax-H3 regeneration requires both clean video and clean audio latents")
        if source_video_latents is not None:
            validate_source_latents(
                source_video_latents,
                source_audio_latents,
                video_shape=(1, int(self.config.get("in_channels", 24)), latent_frames, latent_height, latent_width),
                audio_shape=(AUDIO_CHANNELS, int(self.config.get("audio_in_channels", 32)), num_audio_latents),
            )
            self.start_step_index = validate_resample_start_step(resample_start_step, self.infer_steps)
            index = self.start_step_index
            resampling_metadata = {
                "mode": "suffix",
                "start_step_index": index,
                "remaining_steps": self.infer_steps - index,
                "q": 1.0 - index / self.infer_steps,
                "video_sigma": float(self.video_sigmas[index]),
                "audio_sigma": float(self.audio_sigmas[index]),
                "video_timestep": 1.0 - float(self.video_sigmas[index]),
                "audio_timestep": 1.0 - float(self.audio_sigmas[index]),
            }
            logger.info(f"MiniMax-H3 regeneration schedule: {resampling_metadata}")

        # LCM follows Pika's independent initial, renoise and condition streams.
        # Euler/reference_blend retain the released CPU channel-major stream.
        lcm = self.scheduler_type == "lcm"
        self.generator = torch.Generator(device=AI_DEVICE if lcm else "cpu").manual_seed(int(seed))
        self.renoise_generator = torch.Generator(device=AI_DEVICE).manual_seed(int(seed) + 1) if lcm else None
        condition_generator = torch.Generator(device=AI_DEVICE).manual_seed(int(seed) + 7919) if lcm else self.generator
        self.lcm_video_shape = (1, latent_frames, int(self.config.get("in_channels", 24)), latent_height, latent_width)
        self.lcm_audio_shape = (1, num_audio_latents, AUDIO_CHANNELS * int(self.config.get("audio_in_channels", 32)))
        if lcm:
            target_video_rows, target_audio_rows = self._lcm_noise(self.generator)
        condition_video_latents = condition_video_latents or []
        condition_audio_latents = condition_audio_latents or []
        if lcm and self.config["model_variant"] == "fl2av":
            condition_video_latents = [latent.bfloat16() for latent in condition_video_latents]
            condition_audio_latents = [latent.bfloat16() for latent in condition_audio_latents]
        condition_video_rows = []
        for clean in condition_video_latents:
            clean_rows = patchify_video_latents(clean.float(), patch_size).to(AI_DEVICE)
            if lcm:
                external_shape = (clean.shape[0], clean.shape[2], clean.shape[1], clean.shape[3], clean.shape[4])
                noise = torch.randn(external_shape, generator=condition_generator, device=AI_DEVICE, dtype=torch.float32).permute(0, 2, 1, 3, 4)
                noise_rows = patchify_video_latents(noise, patch_size)
                condition_video_rows.append(KEYFRAME_NOISE_AUG * clean_rows + (1.0 - KEYFRAME_NOISE_AUG) * noise_rows)
                continue
            noise = torch.randn(clean.shape, generator=self.generator, device="cpu", dtype=torch.float32)
            noise_rows = patchify_video_latents(noise.to(AI_DEVICE), patch_size)
            # Match Diffusers' ``scheduler.scale_noise`` exactly: the
            # conditioning VAE rows are moved first and mixed on the execution
            # device, with the scalar represented in the sample dtype.  Doing
            # this FP32 operation on CPU differs by an ulp on CUDA and that
            # perturbation is amplified by the 48-layer denoiser.
            timestep = torch.tensor(KEYFRAME_NOISE_AUG, dtype=clean_rows.dtype, device=clean_rows.device)
            condition_video_rows.append(timestep * clean_rows + (1.0 - timestep) * noise_rows)

        if not lcm:
            video_noise = torch.randn(
                (1, int(self.config.get("in_channels", 24)), latent_frames, latent_height, latent_width),
                generator=self.generator,
                device="cpu",
                dtype=torch.float32,
            )
            target_video_rows = patchify_video_latents(video_noise, patch_size).to(AI_DEVICE)
        if source_video_latents is not None:
            clean_rows = patchify_video_latents(source_video_latents.float(), patch_size)
            target_video_rows = flow_renoise(clean_rows, target_video_rows, self.video_sigmas[self.start_step_index])
        self.video_latents = torch.cat(condition_video_rows + [target_video_rows])
        self.fixed_audio = target_audio_latents is not None
        if self.fixed_audio:
            target_audio_rows = target_audio_latents.float().transpose(1, 2).reshape(num_audio_latents * AUDIO_CHANNELS, -1)
        elif not lcm:
            target_audio_rows = torch.randn(
                (num_audio_latents * AUDIO_CHANNELS, int(self.config.get("audio_in_channels", 32))),
                generator=self.generator,
                device="cpu",
                dtype=torch.float32,
            )
        if source_audio_latents is not None:
            clean_rows = source_audio_latents.transpose(1, 2).reshape(-1, source_audio_latents.shape[1])
            target_audio_rows = flow_renoise(clean_rows, target_audio_rows.to(AI_DEVICE), self.audio_sigmas[self.start_step_index])
        condition_audio_rows = [latent.transpose(1, 2).reshape(-1, latent.shape[1]).float().to(AI_DEVICE) for latent in condition_audio_latents]
        self.audio_latents = torch.cat(condition_audio_rows + [target_audio_rows.to(AI_DEVICE)])

        if references is None:
            self.layout_cpu = build_packed_sequence(text_token_tags.cpu(), latent_frames, latent_height, latent_width, num_audio_latents, patch_size, keyframe_anchors)
        else:
            self.layout_cpu = build_ref2av_packed_sequence(text_token_tags.cpu(), references, latent_frames, latent_height, latent_width, num_audio_latents, patch_size)
        self.layout = _layout_to_device(self.layout_cpu, AI_DEVICE)
        self.num_frames = num_frames
        self.height = height
        self.width = width
        self.num_latent_frames = latent_frames
        self.latent_height = latent_height
        self.latent_width = latent_width
        self.num_audio_latents = num_audio_latents
        self.num_condition_video_rows = self.layout_cpu.num_condition_video_rows
        self.num_condition_audio_rows = self.layout_cpu.num_condition_audio_rows
        self.step_index = self.start_step_index
        self.video_noise_pred = None
        self.audio_noise_pred = None

    def step_pre(self, step_index, *, warmup=False):
        self.step_index = int(step_index)
        self.is_warmup_step = warmup
        video_timestep = float(self.video_timesteps[self.step_index])
        audio_timestep = 1.0 if self.fixed_audio else float(self.audio_timesteps[self.step_index])
        unique, inverse = build_row_timesteps(self.layout_cpu, video_timestep, audio_timestep)
        self.unique_timesteps_cpu = unique
        self.unique_timesteps = unique.to(AI_DEVICE)
        self.timestep_indices = inverse.to(AI_DEVICE)

    def _lcm_noise(self, generator):
        """Draw video then audio in Pika's layouts before packing target rows."""
        video = torch.randn(self.lcm_video_shape, generator=generator, device=generator.device, dtype=torch.float32)
        audio = torch.randn(self.lcm_audio_shape, generator=generator, device=generator.device, dtype=torch.float32)
        video = patchify_video_latents(video.permute(0, 2, 1, 3, 4), tuple(self.config.get("patch_size", (1, 2, 2))))
        audio = audio.reshape(1, self.lcm_audio_shape[1], AUDIO_CHANNELS, -1).permute(0, 2, 1, 3).reshape(-1, self.lcm_audio_shape[2] // AUDIO_CHANNELS)
        return video, audio

    @staticmethod
    def _step(sample, model_output, timestep, sigmas, step_index, scheduler_type, noise=None):
        sigma = sigmas[step_index].to(device=sample.device, dtype=torch.float32)
        sigma_next = sigmas[step_index + 1].to(device=sample.device, dtype=torch.float32)
        if scheduler_type == "euler":
            # Match MiniMaxH3T2AVDmdTrainer.run_back_simulation exactly.
            return sample.float() + (sigma - sigma_next) * model_output.float()
        if scheduler_type == "lcm":
            clean = sample.float() + sigma * model_output.float()
            if step_index == len(sigmas) - 2:
                return clean
            return (1.0 - sigma_next) * clean + sigma_next * noise
        # H3 predicts a data-ward velocity.  Keep the round trip through
        # timestep separate from the stored sigma grid to match the reference.
        sigma_from_timestep = 1.0 - timestep.to(device=sample.device, dtype=sample.dtype)
        denoised = sample + sigma_from_timestep * model_output
        ratio = sigma_next / sigma
        return ratio * sample.float() + (1.0 - ratio) * denoised.float()

    def step_post(self):
        if self.video_noise_pred is None or self.audio_noise_pred is None:
            raise RuntimeError("MiniMax-H3 transformer did not populate both velocity predictions")
        condition_video_rows = self.layout.num_condition_video_rows
        condition_audio_rows = self.layout.num_condition_audio_rows
        video_noise = audio_noise = None
        if self.scheduler_type == "lcm" and self.step_index < self.infer_steps - 1:
            video_noise, audio_noise = self._lcm_noise(self.renoise_generator)
        self.video_latents[condition_video_rows:] = self._step(
            self.video_latents[condition_video_rows:],
            self.video_noise_pred[condition_video_rows:].float(),
            self.video_timesteps[self.step_index],
            self.video_sigmas,
            self.step_index,
            self.scheduler_type,
            video_noise,
        )
        if self.fixed_audio:
            return
        self.audio_latents[condition_audio_rows:] = self._step(
            self.audio_latents[condition_audio_rows:],
            self.audio_noise_pred[condition_audio_rows:].float(),
            self.audio_timesteps[self.step_index],
            self.audio_sigmas,
            self.step_index,
            self.scheduler_type,
            audio_noise,
        )

    def project_clean(self):
        """End a draft prefix using the last evaluated, still pre-update state.

        This replaces step_post at the final prefix step. Applying a regular
        update first would mix x at sigma_next with velocity at sigma and
        over-extrapolate. Only target rows are projected; keyframes and Ref2AV
        image/video/audio reference rows, their layout and timesteps stay fixed.
        """
        if self.draft_steps is None or self.step_index != self.draft_steps - 1:
            raise RuntimeError("MiniMax-H3 clean projection requires the final configured draft prefix step")
        if self.video_noise_pred is None or self.audio_noise_pred is None:
            raise RuntimeError("MiniMax-H3 transformer did not populate both velocity predictions")
        condition_video_rows = self.layout.num_condition_video_rows
        condition_audio_rows = self.layout.num_condition_audio_rows
        self.video_latents[condition_video_rows:] = flow_predict_clean(self.video_latents[condition_video_rows:], self.video_noise_pred[condition_video_rows:], self.video_sigmas[self.step_index])
        self.audio_latents[condition_audio_rows:] = flow_predict_clean(self.audio_latents[condition_audio_rows:], self.audio_noise_pred[condition_audio_rows:], self.audio_sigmas[self.step_index])
        draft_metadata = {
            "mode": "prefix_velocity_projection",
            "formula": "x_clean_hat = x_sigma + sigma * velocity_dataward",
            "sample_state": "pre_update_at_last_evaluated_step",
            "is_clean_estimate": True,
            "draft_steps": self.draft_steps,
            "original_infer_steps": self.infer_steps,
            "model_evaluations": self.draft_steps,
            "last_step_index": self.step_index,
            "video_sigma": float(self.video_sigmas[self.step_index]),
            "audio_sigma": float(self.audio_sigmas[self.step_index]),
            "video_timestep": float(self.video_timesteps[self.step_index]),
            "audio_timestep": float(self.audio_timesteps[self.step_index]),
            "original_video_sigmas": self.video_sigmas.detach().cpu().tolist(),
            "original_audio_sigmas": self.audio_sigmas.detach().cpu().tolist(),
        }
        logger.info(f"MiniMax-H3 draft clean estimate: {draft_metadata}")

    def clear(self):
        self.start_step_index = 0
        self.step_index = 0
        self.draft_steps = None
        self.is_warmup_step = False
        for name in (
            "video_latents",
            "audio_latents",
            "video_noise_pred",
            "audio_noise_pred",
            "layout",
            "layout_cpu",
            "unique_timesteps_cpu",
            "unique_timesteps",
            "timestep_indices",
        ):
            setattr(self, name, None)
        self.generator = None
        self.renoise_generator = None
