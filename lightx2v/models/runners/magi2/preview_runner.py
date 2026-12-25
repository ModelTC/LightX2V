# SPDX-License-Identifier: Apache-2.0
"""MAGI-2-preview multi-stage audio-video runner (Preview MoE DiT -> Refiner GQA DiT -> TurboVAE + AudioVAE)."""

from __future__ import annotations

from contextlib import suppress

import torch
import torch.distributed as dist
from PIL import Image
from loguru import logger

from lightx2v.models.audio_encoders.hf.magi2 import load_magi2_audio_vae
from lightx2v.models.input_encoders.hf.magi2 import Magi2Qwen35Encoder, ensure_figure_phrase
from lightx2v.models.networks.magi2.kernels import clear_magi2_runtime_caches
from lightx2v.models.networks.magi2.packing import (
    AUDIO_LATENT_DIM,
    AUDIO_LATENT_FPS,
    MAGI2_CLIP_SECONDS,
    MAGI2_PREVIEW_FPS,
    MAGI2_REFINER_FPS,
    build_coords,
    build_layout,
    build_timesteps,
)
from lightx2v.models.networks.magi2.preview_model import Magi2PreviewModel
from lightx2v.models.networks.magi2.refiner_model import Magi2RefinerModel
from lightx2v.models.runners.magi2.base_magi2_runner import Magi2BaseRunner, torch_device_module
from lightx2v.models.runners.magi2.preview_config import MAGI2_NEGATIVE_PROMPT
from lightx2v.models.schedulers.magi2 import Magi2Scheduler, apply_guidance
from lightx2v.models.video_encoders.hf.magi2 import Magi2WanImageVAE, load_magi2_turbo_vae
from lightx2v.server.metrics import monitor_cli
from lightx2v.utils.envs import GET_RECORDER_MODE
from lightx2v.utils.profiler import ProfilingContext4DebugL1, ProfilingContext4DebugL2
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v.utils.request_defaults import get_input_value

_MAGI2_BASE_FRAMES = round(MAGI2_CLIP_SECONDS * MAGI2_REFINER_FPS)


def _latent_grid(*, height: int, width: int, frames: int, vae_stride: tuple[int, int, int]) -> tuple[int, int, int]:
    stride_t, stride_h, stride_w = vae_stride
    return ((frames - 1) // stride_t + 1, height // stride_h, width // stride_w)


def _load_pil_images(image_path) -> list[Image.Image]:
    if not image_path:
        return []
    items = image_path if isinstance(image_path, (list, tuple)) else [image_path]
    return [item.convert("RGB") if isinstance(item, Image.Image) else Image.open(item).convert("RGB") for item in items]


@RUNNER_REGISTER("magi2-preview")
class Magi2PreviewRunner(Magi2BaseRunner):
    """Runner for legacy sand-ai/MAGI-2-preview (two-stage Preview + Refiner T2AV / TI2V)."""

    _WARMUP_SHAPES = (([512, 896], [1088, 1920]),)
    _WARMUP_STEP_COUNT = 1
    _WARMUP_PROMPTS = (
        "A sunlit beach at sunset.",
        "A red classic car drives smoothly down a winding misty mountain highway surrounded by tall emerald pine trees under soft morning sunlight.",
    )

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.preview_model: Magi2PreviewModel | None = None
        self.refiner_model: Magi2RefinerModel | None = None
        self.text_encoder: Magi2Qwen35Encoder | None = None
        self.image_vae: Magi2WanImageVAE | None = None
        self.turbo_vae = None
        self.audio_vae = None
        self.scheduler: Magi2Scheduler | None = None

    def init_scheduler(self) -> None:
        self.scheduler = Magi2Scheduler(self.config)

    @ProfilingContext4DebugL2("Load models")
    def load_model(self) -> None:
        self.preview_model = Magi2PreviewModel(
            model_path=self.config["preview_ckpt"],
            config=self.config,
            device=self.device,
            param_dtype=self.param_dtype,
            sp_group=self.sp_group,
            ep_group=self.ep_group,
        )
        if self.config.get("load_refiner", True):
            self.refiner_model = Magi2RefinerModel(
                model_path=self.config["refiner_ckpt"],
                config=self.config,
                device=self.device,
                param_dtype=self.param_dtype,
                sp_group=self.sp_group,
            )

        self.text_encoder = Magi2Qwen35Encoder(
            checkpoint_dir=self.config["text_encoder_ckpt"],
            device=self.device,
            param_dtype=self.param_dtype,
            skip_layer=int(self.config.get("text_encoder_skip_layer", 2)),
            max_length=int(self.config.get("text_encoder_max_length", 7000)),
            cpu_offload=bool(self.config.get("text_encoder_cpu_offload", True)),
        )

        # Rank 0 encodes TI2V conditioning images and audio latents; all ranks run TurboVAE when parallel decode is on.
        if self.is_main_process:
            self.image_vae = Magi2WanImageVAE(
                vae_pth=self.config["video_vae_ckpt"],
                device=self.device,
                dtype=torch.float32,
                cpu_offload=bool(self.config.get("vae_cpu_offload", False) or self.config.get("use_turbo_vae", True)),
            )
            self.audio_vae = load_magi2_audio_vae(
                component_path=self.config["audio_vae_ckpt"],
                device=self.device,
                dtype=torch.float32,
                cpu_offload=bool(self.config.get("vae_cpu_offload", False)),
            )

        if self.config.get("use_turbo_vae", True) and (self.is_main_process or self.config.get("vae_decode_parallel", True)):
            self.turbo_vae = load_magi2_turbo_vae(
                component_path=self.config["turbo_vae_ckpt"],
                device=self.device,
                param_dtype=self.param_dtype,
                cpu_offload=bool(self.config.get("vae_cpu_offload", False)),
                use_compile=bool(self.config.get("use_compile", False)),
                compile_backend=str(self.config.get("compile_backend", "default")),
                compile_options=self.config.get("compile_options"),
            )

    def _encode_ref_images(
        self,
        images: list[Image.Image],
        *,
        preview_height: int,
        preview_width: int,
    ) -> tuple[torch.Tensor | None, list[tuple[int, int]], list[int]]:
        if not images:
            return None, [], []

        def _encode_rank0():
            assert self.image_vae is not None
            return self.image_vae.encode_images(
                images,
                preview_height=preview_height,
                preview_width=preview_width,
            )

        patches, latent_hw, counts = self.broadcast_rank0_object(_encode_rank0, label="preview image encoding")
        return patches.to(self.device).contiguous(), latent_hw, counts

    def _build_packed_inputs(
        self,
        *,
        video_thw: tuple[int, int, int],
        audio_tokens: int,
        text_tokens: int,
        ref_latent_hw: list[tuple[int, int]] = (),
        ref_patch_counts: list[int] = (),
    ):
        layout = build_layout(
            video_latent_thw=video_thw,
            audio_tokens=audio_tokens,
            text_tokens=text_tokens,
            device=self.device,
            ref_patch_counts=ref_patch_counts,
        )
        coords = build_coords(
            video_latent_shape=video_thw,
            audio_tokens=audio_tokens,
            text_tokens=text_tokens,
            device=self.device,
            ref_latent_hw=ref_latent_hw,
            ref_patch_counts=ref_patch_counts,
        )
        return layout, coords

    def _denoise_stage(
        self,
        *,
        model,
        steps: int,
        video_scale: float,
        audio_scale: float,
        skimmed_scale: float | None,
        layout_cond,
        coords_cond: torch.Tensor,
        prompt_embeds: torch.Tensor,
        layout_uncond,
        coords_uncond: torch.Tensor | None,
        neg_embeds: torch.Tensor | None,
        ref_patches: torch.Tensor | None,
        ref_special: torch.Tensor | None,
        stage_name: str | None = None,
    ) -> None:
        assert self.scheduler is not None
        assert self.scheduler.timesteps is not None
        use_guidance = neg_embeds is not None and (video_scale > 1.0 or audio_scale > 1.0)
        extra_ref = {"ref_patches": ref_patches, "ref_special": ref_special} if ref_patches is not None else {}

        with ProfilingContext4DebugL2("Run DiT"):
            for step_idx in range(steps):
                with ProfilingContext4DebugL1(
                    "Run Dit every step",
                    recorder_mode=GET_RECORDER_MODE(),
                    metrics_func=monitor_cli.lightx2v_run_per_step_dit_duration,
                    metrics_labels=[step_idx + 1, steps],
                ):
                    self.check_stop()
                    if stage_name:
                        logger.info(f"==> {stage_name} step_index: {step_idx + 1} / {steps}")
                    else:
                        logger.info(f"==> step_index: {step_idx + 1} / {steps}")

                    with ProfilingContext4DebugL1("step_pre"):
                        step_t = self.scheduler.timesteps[step_idx].to(self.device)
                        video = self.scheduler.video_latents
                        audio = self.scheduler.audio_latents
                        assert video is not None

                    with ProfilingContext4DebugL1("🚀 infer_main"):
                        if not use_guidance:
                            t_cond = build_timesteps(layout=layout_cond, video_t=step_t, audio_t=step_t)
                            pred_v, pred_a = model(
                                video_latents=video,
                                audio_latents=audio,
                                text_embeds=prompt_embeds,
                                layout=layout_cond,
                                coords=coords_cond,
                                timestep=t_cond,
                                **extra_ref,
                            )
                        elif self.cfg_group is not None and self.cfg_p_size == 2:
                            assert layout_uncond is not None and coords_uncond is not None and neg_embeds is not None
                            if self.cfg_rank == 0:
                                t_local = build_timesteps(layout=layout_cond, video_t=step_t, audio_t=step_t)
                                local_v, local_a = model(
                                    video_latents=video,
                                    audio_latents=audio,
                                    text_embeds=prompt_embeds,
                                    layout=layout_cond,
                                    coords=coords_cond,
                                    timestep=t_local,
                                    **extra_ref,
                                )
                            else:
                                t_local = build_timesteps(layout=layout_uncond, video_t=step_t, audio_t=step_t)
                                local_v, local_a = model(
                                    video_latents=video,
                                    audio_latents=audio,
                                    text_embeds=neg_embeds,
                                    layout=layout_uncond,
                                    coords=coords_uncond,
                                    timestep=t_local,
                                    **extra_ref,
                                )
                            v_pair = torch.empty((2, *local_v.shape), dtype=local_v.dtype, device=local_v.device)
                            dist.all_gather_into_tensor(v_pair, local_v.contiguous(), group=self.cfg_group)
                            cond_v, uncond_v = v_pair[0], v_pair[1]
                            if local_a is not None:
                                a_pair = torch.empty((2, *local_a.shape), dtype=local_a.dtype, device=local_a.device)
                                dist.all_gather_into_tensor(a_pair, local_a.contiguous(), group=self.cfg_group)
                                cond_a, uncond_a = a_pair[0], a_pair[1]
                            else:
                                cond_a, uncond_a = None, None
                            pred_v = apply_guidance(latent=video, cond=cond_v, uncond=uncond_v, guidance_scale=video_scale, skimmed_scale=skimmed_scale)
                            pred_a = (
                                apply_guidance(latent=audio, cond=cond_a, uncond=uncond_a, guidance_scale=audio_scale, skimmed_scale=skimmed_scale)
                                if (cond_a is not None and uncond_a is not None)
                                else cond_a
                            )
                        else:
                            t_c = build_timesteps(layout=layout_cond, video_t=step_t, audio_t=step_t)
                            cond_v, cond_a = model(
                                video_latents=video,
                                audio_latents=audio,
                                text_embeds=prompt_embeds,
                                layout=layout_cond,
                                coords=coords_cond,
                                timestep=t_c,
                                **extra_ref,
                            )
                            assert layout_uncond is not None and coords_uncond is not None and neg_embeds is not None
                            t_u = build_timesteps(layout=layout_uncond, video_t=step_t, audio_t=step_t)
                            uncond_v, uncond_a = model(
                                video_latents=video,
                                audio_latents=audio,
                                text_embeds=neg_embeds,
                                layout=layout_uncond,
                                coords=coords_uncond,
                                timestep=t_u,
                                **extra_ref,
                            )
                            pred_v = apply_guidance(latent=video, cond=cond_v, uncond=uncond_v, guidance_scale=video_scale, skimmed_scale=skimmed_scale)
                            pred_a = (
                                apply_guidance(latent=audio, cond=cond_a, uncond=uncond_a, guidance_scale=audio_scale, skimmed_scale=skimmed_scale)
                                if (cond_a is not None and uncond_a is not None)
                                else cond_a
                            )

                    with ProfilingContext4DebugL1("step_post"):
                        self.scheduler.step(step_t, pred_v, pred_a)

    def _run_generation(self, input_info, *, override_preview_steps: int | None = None, override_refiner_steps: int | None = None):
        assert self.preview_model is not None and self.text_encoder is not None and self.scheduler is not None

        size = input_info.size or get_input_value(self.config, "size", [1088, 1920])
        target_h, target_w = int(size[0]), int(size[1])
        preview_h, preview_w = int(input_info.preview_size[0]), int(input_info.preview_size[1])

        req_enable_refiner = bool(input_info.enable_refiner) and (target_h, target_w) != (preview_h, preview_w)
        if req_enable_refiner and self.refiner_model is None:
            raise ValueError("enable_refiner=True requested, but Refiner weights were not loaded at startup (set load_refiner=true)")

        images = _load_pil_images(getattr(input_info, "image_path", None))
        prompt = input_info.prompt
        if not prompt.strip():
            raise ValueError("MAGI-2-preview requires a non-empty prompt")
        if images:
            prompt = ensure_figure_phrase(prompt)

        negative_prompt = input_info.negative_prompt
        use_guidance = bool(self.config.get("enable_cfg", True))

        # Ensure Refiner is offloaded to pinned CPU during Stage 1 when stage_offload is active.
        if self.config.get("stage_offload", True) and self.refiner_model is not None and not self.config.get("cpu_offload", False):
            self.refiner_model.offload_to_cpu()

        with ProfilingContext4DebugL2("Run Encoders"):
            with ProfilingContext4DebugL1(
                "Run VAE Encoder",
                recorder_mode=GET_RECORDER_MODE(),
                metrics_func=monitor_cli.lightx2v_run_vae_encoder_image_duration,
                metrics_labels=["Magi2PreviewRunner"],
            ):
                ref_patches, ref_latent_hw, ref_patch_counts = self._encode_ref_images(
                    images,
                    preview_height=preview_h,
                    preview_width=preview_w,
                )
            with ProfilingContext4DebugL1(
                "Run Text Encoder",
                recorder_mode=GET_RECORDER_MODE(),
                metrics_func=monitor_cli.lightx2v_run_text_encode_duration,
                metrics_labels=["Magi2PreviewRunner"],
            ):
                prompt_embeds, neg_embeds, ref_special = self.text_encoder.encode(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    use_guidance=use_guidance,
                    num_ref_images=len(ref_patch_counts),
                )

        if self.config.get("stage_offload", True) and not self.config.get("cpu_offload", False):
            self.preview_model.load_to_device()

        preview_arch = self.preview_model.arch_config
        preview_thw = _latent_grid(height=preview_h, width=preview_w, frames=_MAGI2_BASE_FRAMES, vae_stride=preview_arch.vae_stride)
        audio_latent_fps = float(self.config.get("audio_latent_fps", AUDIO_LATENT_FPS))
        audio_tokens = round(MAGI2_CLIP_SECONDS * audio_latent_fps) if input_info.generate_audio else 0

        preview_steps = int(override_preview_steps if override_preview_steps is not None else input_info.infer_steps)
        self.scheduler.init_preview(
            num_steps=preview_steps,
            preview_thw=preview_thw,
            video_channels=preview_arch.video_in_channels,
            audio_tokens=audio_tokens,
            audio_dim=AUDIO_LATENT_DIM,
            device=self.device,
            seed=int(input_info.seed),
        )

        layout_cond, coords_cond = self._build_packed_inputs(
            video_thw=preview_thw,
            audio_tokens=audio_tokens,
            text_tokens=prompt_embeds.shape[0],
            ref_latent_hw=ref_latent_hw,
            ref_patch_counts=ref_patch_counts,
        )
        if neg_embeds is not None:
            layout_uncond, coords_uncond = self._build_packed_inputs(
                video_thw=preview_thw,
                audio_tokens=audio_tokens,
                text_tokens=neg_embeds.shape[0],
                ref_latent_hw=ref_latent_hw,
                ref_patch_counts=ref_patch_counts,
            )
        else:
            layout_uncond, coords_uncond = None, None

        skimmed_scale = float(input_info.skimmed_guidance_scale) if input_info.use_skimmed_guidance else None
        self._denoise_stage(
            model=self.preview_model,
            steps=preview_steps,
            video_scale=float(input_info.guidance_scale),
            audio_scale=float(input_info.audio_guidance_scale),
            skimmed_scale=skimmed_scale,
            layout_cond=layout_cond,
            coords_cond=coords_cond,
            prompt_embeds=prompt_embeds,
            layout_uncond=layout_uncond,
            coords_uncond=coords_uncond,
            neg_embeds=neg_embeds,
            ref_patches=ref_patches,
            ref_special=ref_special,
        )

        # Stage 2: Refiner (1080p)
        if req_enable_refiner:
            clear_magi2_runtime_caches()
            torch_device_module.empty_cache()
            assert self.refiner_model is not None
            if self.config.get("stage_offload", True) and not self.config.get("cpu_offload", False):
                self.preview_model.offload_to_cpu()
                self.refiner_model.load_to_device()

            refiner_arch = self.refiner_model.arch_config
            target_thw = _latent_grid(height=target_h, width=target_w, frames=_MAGI2_BASE_FRAMES, vae_stride=refiner_arch.vae_stride)
            refiner_steps = int(override_refiner_steps if override_refiner_steps is not None else input_info.refiner_steps)
            self.scheduler.prepare_refiner_handoff(target_thw=target_thw, num_steps=refiner_steps, device=self.device)

            ref_layout_c, ref_coords_c = self._build_packed_inputs(
                video_thw=target_thw,
                audio_tokens=0,
                text_tokens=prompt_embeds.shape[0],
            )
            if neg_embeds is not None:
                ref_layout_u, ref_coords_u = self._build_packed_inputs(
                    video_thw=target_thw,
                    audio_tokens=0,
                    text_tokens=neg_embeds.shape[0],
                )
            else:
                ref_layout_u, ref_coords_u = None, None

            self._denoise_stage(
                model=self.refiner_model,
                steps=refiner_steps,
                video_scale=float(input_info.refiner_guidance_scale),
                audio_scale=1.0,
                skimmed_scale=None,
                layout_cond=ref_layout_c,
                coords_cond=ref_coords_c,
                prompt_embeds=prompt_embeds,
                layout_uncond=ref_layout_u,
                coords_uncond=ref_coords_u,
                neg_embeds=neg_embeds,
                ref_patches=None,
                ref_special=None,
                stage_name="Stage 2",
            )

            if self.config.get("stage_offload", True) and not self.config.get("cpu_offload", False):
                self.refiner_model.offload_to_cpu()

        use_turbo = bool(self.config.get("use_turbo_vae", True))
        clear_magi2_runtime_caches()

        # Decode Video + Audio
        active_grid = self.scheduler.active_grid
        assert active_grid is not None and self.scheduler.video_latents is not None
        t_lat, h_lat, w_lat = active_grid
        video_grid_5d = self.scheduler.video_latents.reshape(t_lat, h_lat, w_lat, -1).permute(3, 0, 1, 2).unsqueeze(0).contiguous()

        with ProfilingContext4DebugL1(
            "Run VAE Decoder",
            recorder_mode=GET_RECORDER_MODE(),
            metrics_func=monitor_cli.lightx2v_run_vae_decode_duration,
            metrics_labels=["Magi2PreviewRunner"],
        ):
            with ProfilingContext4DebugL1("Run Video VAE Decoder"):
                if use_turbo:
                    if not self.config.get("vae_decode_parallel", True) and not self.is_main_process:
                        frames_thwc = None
                    else:
                        assert self.turbo_vae is not None
                        frames_thwc = self.turbo_vae.decode_to_uint8(video_grid_5d, parallel=bool(self.config.get("vae_decode_parallel", True)))
                else:
                    if not self.is_main_process:
                        frames_thwc = None
                    else:
                        if self.config.get("stage_offload", True) and not self.config.get("cpu_offload", False):
                            self.preview_model.offload_to_cpu()
                        assert self.image_vae is not None
                        frames_thwc = self.image_vae.decode_to_uint8(video_grid_5d)

            audio_latents = self.scheduler.preview_audio_latents if req_enable_refiner else self.scheduler.audio_latents
            audio_waveform = None
            with ProfilingContext4DebugL1("Run Audio VAE Decoder"):
                if self.is_main_process and audio_latents is not None and audio_latents.numel() > 0:
                    assert self.audio_vae is not None
                    audio_waveform = self.audio_vae.decode(audio_latents)

        fps = float(MAGI2_REFINER_FPS if req_enable_refiner else MAGI2_PREVIEW_FPS)
        return frames_thwc, audio_waveform, fps

    def _prepare_warmup_inputs(self, warmup_index: int, task: str, preview_size: list[int], target_size: list[int], enable_refiner: bool):
        req_data = {
            "task": task,
            "seed": 0,
            "prompt": self._WARMUP_PROMPTS[warmup_index % len(self._WARMUP_PROMPTS)],
            "negative_prompt": MAGI2_NEGATIVE_PROMPT if self.config.get("enable_cfg", True) else "",
            "size": target_size,
            "preview_size": preview_size,
            "enable_refiner": enable_refiner,
            "generate_audio": bool(get_input_value(self.config, "generate_audio", True)),
            "return_result_tensor": True,
        }
        if task == "i2av":
            req_data["image_path"] = Image.new("RGB", (preview_size[1], preview_size[0]), color=0)
        return self.create_input_info(req_data)

    def run_warmup(self) -> None:
        default_preview, default_target = self._WARMUP_SHAPES[0]
        default_size = list(get_input_value(self.config, "size", default_target))
        preview_size = list(get_input_value(self.config, "preview_size", default_preview))
        enable_refiner = bool(get_input_value(self.config, "enable_refiner", True)) and (self.refiner_model is not None)
        warmup_tasks = [t for t in self.supported_tasks if t in ("t2av", "i2av")] or [self.supported_tasks[0]]

        # Keep warmup short (1 preview step + 1 refiner step) to trace compile/NCCL/VAE graphs cleanly.
        for warmup_index, task in enumerate(warmup_tasks):
            info = self._prepare_warmup_inputs(warmup_index, task, preview_size, default_size, enable_refiner)
            try:
                self._run_generation(
                    info,
                    override_preview_steps=self._WARMUP_STEP_COUNT,
                    override_refiner_steps=self._WARMUP_STEP_COUNT,
                )
                if self.world_size > 1:
                    dist.barrier()
            finally:
                self.clear_warmup_state()

        if self.config.get("stage_offload", True) and not self.config.get("cpu_offload", False):
            if self.refiner_model is not None:
                self.refiner_model.offload_to_cpu()
            if self.preview_model is not None:
                self.preview_model.load_to_device()

    def close(self) -> None:
        clear_magi2_runtime_caches()
        for mod in (self.preview_model, self.refiner_model, self.turbo_vae):
            if mod is not None:
                with suppress(Exception):
                    mod.close()
        super().close()
