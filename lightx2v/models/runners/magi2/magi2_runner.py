# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 multi-stage audio-video runner (Preview MoE DiT -> Refiner GQA DiT -> TurboVAE + AudioVAE)."""

from __future__ import annotations

import os
import time
from contextlib import suppress
from fractions import Fraction
from pathlib import Path

import av
import torch
import torch.distributed as dist
from PIL import Image
from loguru import logger

from lightx2v.models.audio_encoders.hf.magi2 import load_magi2_audio_vae
from lightx2v.models.input_encoders.hf.magi2 import Magi2Qwen35Encoder, ensure_figure_phrase
from lightx2v.models.networks.magi2 import Magi2PreviewModel, Magi2RefinerModel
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
from lightx2v.models.runners.base_runner import BaseRunner
from lightx2v.models.runners.magi2.config import MAGI2_NEGATIVE_PROMPT
from lightx2v.models.schedulers.magi2 import Magi2Scheduler, apply_guidance
from lightx2v.models.video_encoders.hf.magi2 import Magi2WanImageVAE, load_magi2_turbo_vae
from lightx2v.utils.ltx2_media_io import Audio, _prepare_audio_stream, _write_audio
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v.utils.video_io import DEFAULT_X264_OPTIONS
from lightx2v_platform.base.global_var import AI_DEVICE

torch_device_module = getattr(torch, AI_DEVICE)
_MAGI2_BASE_FRAMES = round(MAGI2_CLIP_SECONDS * MAGI2_REFINER_FPS)


def _latent_grid(*, height: int, width: int, frames: int, vae_stride: tuple[int, int, int]) -> tuple[int, int, int]:
    stride_t, stride_h, stride_w = vae_stride
    return ((frames - 1) // stride_t + 1, height // stride_h, width // stride_w)


def _save_av_mp4(
    *,
    frames_thwc: torch.Tensor,
    fps: float,
    audio_waveform: torch.Tensor | None,
    audio_sample_rate: int,
    output_path: str,
    video_codec_options: dict[str, str] | None = None,
) -> None:
    """Encode `(F, H, W, 3)` uint8 frames + optional stereo waveform cleanly to H.264/AAC MP4."""
    frames_np = frames_thwc.cpu().numpy() if isinstance(frames_thwc, torch.Tensor) else frames_thwc
    num_frames, height, width, _ = frames_np.shape
    if height % 2 or width % 2:
        raise ValueError(f"H.264 requires even dimensions, got {width}x{height}")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fps_frac = Fraction(25, 2) if abs(fps - 12.5) < 1e-3 else Fraction(int(round(fps)), 1)

    container = av.open(output_path, mode="w")
    success = False
    try:
        options = dict(DEFAULT_X264_OPTIONS if video_codec_options is None else video_codec_options)
        stream = container.add_stream("libx264", rate=fps_frac)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.options = options
        stream.codec_context.thread_count = min(16, os.cpu_count() or 8)
        stream.codec_context.thread_type = "FRAME"

        audio_stream = _prepare_audio_stream(container, audio_sample_rate) if audio_waveform is not None else None

        for i in range(num_frames):
            frame = av.VideoFrame.from_ndarray(frames_np[i], format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

        if audio_stream is not None and audio_waveform is not None:
            _write_audio(container, audio_stream, Audio(waveform=audio_waveform.float().cpu(), sampling_rate=audio_sample_rate))
        success = True
    finally:
        container.close()
        if not success:
            Path(output_path).unlink(missing_ok=True)


def _load_pil_images(image_path) -> list[Image.Image]:
    if not image_path:
        return []
    if isinstance(image_path, Image.Image):
        return [image_path.convert("RGB")]
    if isinstance(image_path, str):
        return [Image.open(image_path).convert("RGB")]
    if isinstance(image_path, (list, tuple)):
        out = []
        for item in image_path:
            out.append(item.convert("RGB") if isinstance(item, Image.Image) else Image.open(item).convert("RGB"))
        return out
    raise ValueError(f"Unsupported image_path type: {type(image_path)}")


@RUNNER_REGISTER("magi2")
class Magi2Runner(BaseRunner):
    """Runner for sand-ai/MAGI-2-preview (T2AV and TI2V)."""

    _WARMUP_PROMPTS = (
        "A golden retriever runs along a sunlit sandy beach at sunset, waves crashing softly.",
        "A red classic car drives smoothly down a misty mountain road surrounded by pine trees.",
    )

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        torch.set_float32_matmul_precision("high")
        self.device = torch.device(AI_DEVICE, int(torch_device_module.current_device()))
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.global_rank = dist.get_rank() if dist.is_initialized() else 0
        self.is_main_process = self.global_rank == 0

        self.sp_group: dist.ProcessGroup | None = None
        self.ep_group: dist.ProcessGroup | None = None
        self.cfg_group: dist.ProcessGroup | None = None
        self.cfg_p_size: int = 1
        self.cfg_rank: int = 0

        self.preview_model: Magi2PreviewModel | None = None
        self.refiner_model: Magi2RefinerModel | None = None
        self.text_encoder: Magi2Qwen35Encoder | None = None
        self.image_vae: Magi2WanImageVAE | None = None
        self.turbo_vae = None
        self.audio_vae = None
        self.scheduler: Magi2Scheduler | None = None

    def get_output_extension(self, input_info) -> str:
        return ".mp4"

    def _init_parallel_groups(self) -> None:
        mesh = self.config.get("device_mesh")
        if mesh is not None and self.config.get("seq_parallel", False):
            self.sp_group = mesh.get_group("seq_p")
        elif self.world_size > 1:
            self.sp_group = dist.group.WORLD

        if mesh is not None and self.config.get("cfg_parallel", False):
            self.cfg_group = mesh.get_group("cfg_p")
            self.cfg_p_size = dist.get_world_size(self.cfg_group)
            self.cfg_rank = dist.get_rank(self.cfg_group)
        else:
            self.cfg_group = None
            self.cfg_p_size = 1
            self.cfg_rank = 0

        sp_size = 1 if self.sp_group is None else dist.get_world_size(self.sp_group)
        ep_size = int(self.config.get("ep_size", sp_size))
        if ep_size == 1:
            self.ep_group = None
        elif ep_size == sp_size:
            self.ep_group = self.sp_group
        else:
            for start in range(0, self.world_size, ep_size):
                ep_ranks = list(range(start, start + ep_size))
                pg_ep = dist.new_group(ep_ranks)
                if self.global_rank in ep_ranks:
                    self.ep_group = pg_ep

        logger.info(
            f"[magi2 rank={self.global_rank}] topology: world={self.world_size}, "
            f"cfg={self.cfg_p_size}, sp={sp_size}, ep={ep_size}"
        )

    def init_scheduler(self) -> None:
        self.scheduler = Magi2Scheduler(self.config)

    def load_model(self) -> None:
        self.preview_model = Magi2PreviewModel(
            checkpoint_dir=self.config["preview_ckpt"],
            config=self.config,
            device=self.device,
            param_dtype=torch.bfloat16,
            sp_group=self.sp_group,
            ep_group=self.ep_group,
        )
        if self.config.get("load_refiner", True):
            self.refiner_model = Magi2RefinerModel(
                checkpoint_dir=self.config["refiner_ckpt"],
                config=self.config,
                device=self.device,
                param_dtype=torch.bfloat16,
                sp_group=self.sp_group,
            )

        self.text_encoder = Magi2Qwen35Encoder(
            checkpoint_dir=self.config["text_encoder_ckpt"],
            device=self.device,
            param_dtype=torch.bfloat16,
            skip_layer=int(self.config.get("text_encoder_skip_layer", 2)),
            max_length=int(self.config.get("text_encoder_max_length", 7000)),
            cpu_offload=bool(self.config.get("text_encoder_cpu_offload", True)),
        )

        # Rank 0 encodes TI2V conditioning images and audio latents; all ranks run TurboVAE when parallel decode is on.
        if self.is_main_process:
            self.image_vae = Magi2WanImageVAE(
                vae_pth=self.config["video_vae_ckpt"],
                device=self.device,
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
                param_dtype=torch.bfloat16,
                cpu_offload=bool(self.config.get("vae_cpu_offload", False)),
                use_compile=bool(self.config.get("use_compile", False)),
            )

    def init_modules(self) -> None:
        self._init_parallel_groups()
        self.init_scheduler()
        self.load_model()

    def _encode_ref_images(
        self,
        images: list[Image.Image],
        *,
        preview_height: int,
        preview_width: int,
    ) -> tuple[torch.Tensor | None, list[tuple[int, int]], list[int]]:
        if not images:
            return None, [], []
        if self.is_main_process:
            assert self.image_vae is not None
            patches, latent_hw, counts = self.image_vae.encode_images(
                images,
                preview_height=preview_height,
                preview_width=preview_width,
            )
        else:
            patches, latent_hw, counts = None, [], []

        if self.world_size > 1:
            meta = [tuple(patches.shape), latent_hw, counts] if self.is_main_process else [None, None, None]
            dist.broadcast_object_list(meta, src=0)
            shape, latent_hw, counts = meta
            if not self.is_main_process:
                patches = torch.empty(shape, dtype=torch.float32, device=self.device)
            else:
                patches = patches.to(self.device).contiguous()
            dist.broadcast(patches, src=0)
        return patches, latent_hw, counts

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
    ) -> None:
        assert self.scheduler is not None
        assert self.scheduler.timesteps is not None
        use_guidance = neg_embeds is not None and (video_scale > 1.0 or audio_scale > 1.0)
        extra_ref = {"ref_patches": ref_patches, "ref_special": ref_special} if ref_patches is not None else {}

        for step_idx in range(steps):
            step_t = self.scheduler.timesteps[step_idx].to(self.device)
            video = self.scheduler.video_latents
            audio = self.scheduler.audio_latents
            assert video is not None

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
                    apply_guidance(latent=audio, cond=cond_a, uncond=uncond_a, guidance_scale=audio_scale, skimmed_scale=skimmed_scale) if (cond_a is not None and uncond_a is not None) else cond_a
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
                    apply_guidance(latent=audio, cond=cond_a, uncond=uncond_a, guidance_scale=audio_scale, skimmed_scale=skimmed_scale) if (cond_a is not None and uncond_a is not None) else cond_a
                )

            self.scheduler.step(step_t, pred_v, pred_a)

    def _run_generation(self, input_info, *, override_preview_steps: int | None = None, override_refiner_steps: int | None = None):
        assert self.preview_model is not None and self.text_encoder is not None and self.scheduler is not None

        size = list(getattr(input_info, "size", []) or [1088, 1920])
        target_h, target_w = int(size[0]), int(size[1])
        preview_size = list(getattr(input_info, "preview_size", None) or [512, 896])
        preview_h, preview_w = int(preview_size[0]), int(preview_size[1])

        req_enable_refiner = bool(getattr(input_info, "enable_refiner", True)) and (target_h, target_w) != (preview_h, preview_w)
        if req_enable_refiner and self.refiner_model is None:
            raise ValueError("enable_refiner=True requested, but Refiner weights were not loaded at startup (set load_refiner=true)")

        images = _load_pil_images(getattr(input_info, "image_path", None))
        prompt = str(getattr(input_info, "prompt", "") or "")
        if not prompt.strip():
            raise ValueError("MAGI-2 requires a non-empty prompt")
        if images:
            prompt = ensure_figure_phrase(prompt)

        negative_prompt = str(getattr(input_info, "negative_prompt", "") or MAGI2_NEGATIVE_PROMPT)
        use_guidance = bool(self.config.get("enable_cfg", True))

        torch_device_module.reset_peak_memory_stats(self.device)
        t_total_start = time.perf_counter()
        timings: dict[str, float] = {}
        swap_time = 0.0

        def _mark(name: str, t0: float) -> float:
            torch_device_module.synchronize(self.device)
            dt = time.perf_counter() - t0
            timings[name] = dt
            return time.perf_counter()

        # Ensure Refiner is offloaded to pinned CPU during Stage 1 when stage_offload is active.
        t0 = time.perf_counter()
        if self.config.get("stage_offload", True) and self.refiner_model is not None and not self.config.get("cpu_offload", False):
            self.refiner_model.offload_to_cpu()

        ref_patches, ref_latent_hw, ref_patch_counts = self._encode_ref_images(
            images,
            preview_height=preview_h,
            preview_width=preview_w,
        )
        prompt_embeds, neg_embeds, ref_special = self.text_encoder.encode(
            prompt=prompt,
            negative_prompt=negative_prompt,
            use_guidance=use_guidance,
            num_ref_images=len(ref_patch_counts),
        )
        t0 = _mark("text_encode", t0)

        # Ensure Preview DiT is resident before Stage 1 (when not using per-forward cpu_offload).
        if self.config.get("stage_offload", True) and not self.config.get("cpu_offload", False):
            self.preview_model.load_to_device()
            torch_device_module.synchronize(self.device)
            swap_time += time.perf_counter() - t0
            t0 = time.perf_counter()

        preview_arch = self.preview_model.arch_config
        preview_thw = _latent_grid(height=preview_h, width=preview_w, frames=_MAGI2_BASE_FRAMES, vae_stride=preview_arch.vae_stride)
        generate_audio = bool(getattr(input_info, "generate_audio", True))
        audio_latent_fps = float(self.config.get("audio_latent_fps", AUDIO_LATENT_FPS))
        audio_tokens = round(MAGI2_CLIP_SECONDS * audio_latent_fps) if generate_audio else 0

        preview_steps = int(override_preview_steps if override_preview_steps is not None else getattr(input_info, "infer_steps", 100))
        self.scheduler.init_preview(
            num_steps=preview_steps,
            preview_thw=preview_thw,
            video_channels=preview_arch.video_in_channels,
            audio_tokens=audio_tokens,
            audio_dim=AUDIO_LATENT_DIM,
            device=self.device,
            seed=int(getattr(input_info, "seed", 42)),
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

        skimmed_scale = float(getattr(input_info, "skimmed_guidance_scale", 3.0)) if getattr(input_info, "use_skimmed_guidance", False) else None
        self._denoise_stage(
            model=self.preview_model,
            steps=preview_steps,
            video_scale=float(getattr(input_info, "guidance_scale", 5.0)),
            audio_scale=float(getattr(input_info, "audio_guidance_scale", 7.0)),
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
        t0 = _mark("stage1_preview", t0)

        # Stage 2: Refiner (1080p)
        if req_enable_refiner:
            clear_magi2_runtime_caches()
            torch_device_module.empty_cache()
            assert self.refiner_model is not None
            if self.config.get("stage_offload", True) and not self.config.get("cpu_offload", False):
                self.preview_model.offload_to_cpu()
                self.refiner_model.load_to_device()
                torch_device_module.synchronize(self.device)
                swap_time += time.perf_counter() - t0
                t0 = time.perf_counter()
            timings["stage_swap"] = swap_time

            refiner_arch = self.refiner_model.arch_config
            target_thw = _latent_grid(height=target_h, width=target_w, frames=_MAGI2_BASE_FRAMES, vae_stride=refiner_arch.vae_stride)
            refiner_steps = int(override_refiner_steps if override_refiner_steps is not None else getattr(input_info, "refiner_steps", 5))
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

            ref_scale = float(getattr(input_info, "refiner_guidance_scale", 2.0))
            self._denoise_stage(
                model=self.refiner_model,
                steps=refiner_steps,
                video_scale=ref_scale,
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
            )

            if self.config.get("stage_offload", True) and not self.config.get("cpu_offload", False):
                self.refiner_model.offload_to_cpu()
            t0 = _mark("stage2_refiner", t0)

        use_turbo = bool(self.config.get("use_turbo_vae", True))
        clear_magi2_runtime_caches()
        torch_device_module.empty_cache()

        # Decode Video + Audio
        active_grid = self.scheduler.active_grid
        assert active_grid is not None and self.scheduler.video_latents is not None
        t_lat, h_lat, w_lat = active_grid
        video_grid_5d = self.scheduler.video_latents.reshape(t_lat, h_lat, w_lat, -1).permute(3, 0, 1, 2).unsqueeze(0).contiguous()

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
        t0 = _mark("video_decode", t0)

        audio_latents = self.scheduler.preview_audio_latents if req_enable_refiner else self.scheduler.audio_latents
        audio_waveform = None
        if self.is_main_process and audio_latents is not None and audio_latents.numel() > 0:
            assert self.audio_vae is not None
            audio_waveform = self.audio_vae.decode(audio_latents)
        _mark("audio_decode", t0)

        timings["total"] = time.perf_counter() - t_total_start
        if self.is_main_process:
            peak_gb = torch_device_module.max_memory_allocated(self.device) / (1024**3)
            summary = " ".join(f"{k}={v:.2f}s" for k, v in timings.items())
            logger.info(f"[magi2] stage timings: {summary} peak_vram={peak_gb:.2f}GiB")

        fps = float(MAGI2_REFINER_FPS if req_enable_refiner else MAGI2_PREVIEW_FPS)
        return frames_thwc, audio_waveform, fps

    def run_pipeline(self, input_info):
        self.input_info = input_info
        try:
            frames_thwc, audio_waveform, fps = self._run_generation(input_info)
            if self.world_size > 1:
                dist.barrier()

            if getattr(input_info, "return_result_tensor", False):
                if self.is_main_process:
                    return {
                        "video": frames_thwc,
                        "audio": audio_waveform,
                        "fps": fps,
                        "sampling_rate": int(self.config.get("audio_sampling_rate", 44100)),
                    }
                return {"video": None, "audio": None}

            out_path = getattr(input_info, "save_result_path", None)
            if self.is_main_process and out_path:
                t_mux = time.perf_counter()
                _save_av_mp4(
                    frames_thwc=frames_thwc,
                    fps=fps,
                    audio_waveform=audio_waveform,
                    audio_sample_rate=int(self.config.get("audio_sampling_rate", 44100)),
                    output_path=out_path,
                    video_codec_options=self.config.get("video_codec_options"),
                )
                self.record_output("video", out_path)
                logger.info(f"[magi2] saved video to {out_path} (fps={fps}, av_mux={time.perf_counter() - t_mux:.2f}s)")
            return {"video": None, "audio": None}
        finally:
            self.end_run()

    def clear_warmup_state(self) -> None:
        clear_magi2_runtime_caches()
        if self.scheduler is not None:
            self.scheduler.clear()
        self.input_info = None
        torch_device_module.empty_cache()

    def warmup(self) -> None:
        if not self.config.get("warmup", False):
            return
        logger.info("[Warmup] Starting MAGI-2 startup warmup...")
        req_defaults = self.config.get("request_defaults", {})
        default_size = list(req_defaults.get("size", [1088, 1920]))
        preview_size = list(req_defaults.get("preview_size", [512, 896]))
        enable_refiner = bool(req_defaults.get("enable_refiner", True)) and (self.refiner_model is not None)

        warmup_tasks = [t for t in self.supported_tasks if t in ("t2av", "i2av")]
        if not warmup_tasks:
            warmup_tasks = [self.supported_tasks[0]]

        # Keep warmup short (2 preview steps + 1 refiner step) to trace compile/NCCL/VAE graphs cleanly.
        for idx, task in enumerate(warmup_tasks):
            req_data = {
                "task": task,
                "seed": 0,
                "prompt": self._WARMUP_PROMPTS[idx % len(self._WARMUP_PROMPTS)],
                "negative_prompt": MAGI2_NEGATIVE_PROMPT if self.config.get("enable_cfg", True) else "",
                "size": default_size,
                "preview_size": preview_size,
                "enable_refiner": enable_refiner,
                "generate_audio": bool(req_defaults.get("generate_audio", True)),
                "return_result_tensor": True,
            }
            if task == "i2av":
                req_data["image_path"] = Image.new("RGB", (preview_size[1], preview_size[0]), color=0)

            info = self.create_input_info(req_data)
            try:
                self._run_generation(info, override_preview_steps=2, override_refiner_steps=1)
                if self.world_size > 1:
                    dist.barrier()
            finally:
                self.clear_warmup_state()

        if self.config.get("stage_offload", True) and not self.config.get("cpu_offload", False):
            if self.refiner_model is not None:
                self.refiner_model.offload_to_cpu()
            if self.preview_model is not None:
                self.preview_model.load_to_device()

        logger.info("[Warmup] MAGI-2 warmup completed")
        self._maybe_freeze_gc()

    def end_run(self) -> None:
        if self.scheduler is not None:
            self.scheduler.clear()
        self.input_info = None
        super().end_run()

    def close(self) -> None:
        clear_magi2_runtime_caches()
        for mod in (self.preview_model, self.refiner_model):
            if mod is not None:
                with suppress(Exception):
                    mod.close()
        super().close()
