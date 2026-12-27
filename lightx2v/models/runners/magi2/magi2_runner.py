# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 and MAGI-2 Preview audio-video runners."""

from __future__ import annotations

import os
import time
from contextlib import suppress

import av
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
from lightx2v.models.runners.base_runner import BaseRunner
from lightx2v.models.schedulers.magi2 import Magi2Scheduler, apply_guidance
from lightx2v.models.video_encoders.hf.magi2 import Magi2WanImageVAE, load_magi2_turbo_vae
from lightx2v.utils.audio_io import Audio
from lightx2v.utils.parallel import get_rank_and_world_size, sync_rank_errors
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v.utils.video_io import DEFAULT_X264_OPTIONS, add_x264_stream, atomic_video_output, write_video_chunks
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
    video_codec_options: dict[str, str] | None,
) -> None:
    """Encode `(F, H, W, 3)` uint8 frames + optional stereo waveform cleanly to H.264/AAC MP4."""
    _, height, width, _ = frames_thwc.shape
    if height % 2 or width % 2:
        raise ValueError(f"H.264 requires even dimensions, got {width}x{height}")

    with atomic_video_output(output_path) as temporary, av.open(temporary, mode="w") as container:
        options = DEFAULT_X264_OPTIONS if video_codec_options is None else video_codec_options
        stream = add_x264_stream(container, fps, width, height, options)
        stream.codec_context.thread_count = min(16, os.cpu_count() or 8)
        stream.codec_context.thread_type = "FRAME"
        audio = Audio(audio_waveform, audio_sample_rate) if audio_waveform is not None else None
        write_video_chunks(container, stream, (frames_thwc,), audio)


def _load_pil_images(image_path) -> list[Image.Image]:
    images = image_path if isinstance(image_path, (list, tuple)) else [image_path]
    return [item.convert("RGB") if isinstance(item, Image.Image) else Image.open(item).convert("RGB") for item in images]


@RUNNER_REGISTER("magi2")
def build_magi2_runner(config):
    return Magi2Runner(config) if "base_ckpt" in config else Magi2PreviewRunner(config)


class _Magi2Runner(BaseRunner):
    def __init__(self, config):
        super().__init__(config)
        self.device = torch.device(AI_DEVICE, int(torch_device_module.current_device()))
        self.global_rank, self.world_size = get_rank_and_world_size()
        self.is_main_process = self.global_rank == 0

    def _save_video(self, path, frames, audio, fps):
        t_mux = time.perf_counter()
        _save_av_mp4(
            frames_thwc=frames,
            fps=fps,
            audio_waveform=audio,
            audio_sample_rate=self.sample_rate,
            output_path=path,
            video_codec_options=self.config.get("video_codec_options"),
        )
        self.record_output("video", path)
        logger.info(f"[magi2] saved video to {path} (fps={fps}, av_mux={time.perf_counter() - t_mux:.2f}s)")

    def run_pipeline(self, input_info):
        self.input_info = input_info
        try:
            frames_thwc, audio_waveform, fps = self._run_generation(input_info)
            if self.world_size > 1:
                dist.barrier()

            if input_info.return_result_tensor:
                if self.is_main_process:
                    return {
                        "video": frames_thwc,
                        "audio": audio_waveform,
                        "fps": fps,
                        "sampling_rate": self.sample_rate,
                    }
                return {"video": None, "audio": None}

            out_path = input_info.save_result_path
            if self.is_main_process and out_path and frames_thwc is not None:
                self._save_video(out_path, frames_thwc, audio_waveform, fps)
            return {"video": None, "audio": None}
        finally:
            self.end_run()


class Magi2Runner(_Magi2Runner):
    def init_modules(self):
        from lightx2v.models.networks.magi2.model import Magi2Model

        torch.set_float32_matmul_precision("highest")
        parallel = self.config.get("parallel") or {}
        sp, pp = parallel.get("seq_p_size", 1), parallel.get("pp_size", 1)
        if sp * pp != self.world_size:
            raise ValueError(f"MAGI-2 requires seq_p_size * pp_size = {self.world_size}, got {sp} * {pp}")
        group = self.config["device_mesh"].get_group("seq_p") if sp > 1 else None
        with sync_rank_errors("MAGI-2 model loading"):
            self.model = Magi2Model(self.config, self.device, group)
            if self.is_main_process:
                from .conditions import Magi2Conditions

                self.conditions = Magi2Conditions(self.config, self.device)
                self.sample_rate = self.conditions.sample_rate

    @torch.no_grad()
    def _run_generation(self, info):
        from lightx2v.models.networks.magi2.sequence import VIDEO_FPS, Magi2Sequence
        from lightx2v.models.schedulers.magi2.euler import Magi2EulerScheduler, latent_lengths

        if tuple(info.size) not in ((720, 1280), (1280, 720), (832, 1120), (1120, 832), (960, 960), (640, 1472)):
            raise ValueError("MAGI-2 size must be one of the six supported 720p shapes in [height, width] order")
        if not info.prompt:
            raise ValueError("MAGI-2 requires a prompt")
        height, width = info.size
        frames, audio_len = latent_lengths(info.seconds)
        pipeline = self.model.pipeline
        if info.num_samples > 1 and (not pipeline or info.return_result_tensor or not info.save_result_path):
            raise ValueError("num_samples > 1 requires pipeline parallelism and a file output")
        image = info.image_path if info.task == "i2av" else None
        if info.task == "i2av" and not image:
            raise ValueError("MAGI-2 i2av requires image_path")
        data = [None]
        with sync_rank_errors("MAGI-2 conditioning"):
            if self.is_main_process:
                data[0] = self.conditions.encode(info.prompt, image, info.reference_groups, height, width)
        if self.world_size > 1:
            dist.broadcast_object_list(data, src=0)
        cond = data[0]
        with sync_rank_errors("MAGI-2 sampling inputs"):
            seq = Magi2Sequence((frames, height // 16, width // 16), audio_len, cond, self.model)
            schedulers = []
            if not pipeline or pipeline.first:
                schedulers = [Magi2EulerScheduler(seq, info.seed + n, info.infer_steps, cond["first_frame"]) for n in range(info.num_samples)]
        if pipeline:
            pipeline.run(self.model, seq, schedulers, info.infer_steps, info.num_samples)
        else:
            for i in range(info.infer_steps):
                schedulers[0].step(self.model, seq, i)
                if self.is_main_process:
                    logger.info(f"[magi2] step {i + 1}/{info.infer_steps}")
        del seq
        clear_magi2_runtime_caches()
        frames_thwc = audio = None
        with sync_rank_errors("MAGI-2 decoding"):
            if self.is_main_process:
                for n, scheduler in enumerate(schedulers):
                    frames_thwc = self.conditions.decode_video(scheduler.video)
                    audio = self.conditions.decode_audio(scheduler.audio)
                    if not info.return_result_tensor:
                        # Match FFmpeg -shortest by keeping complete AAC packets within the video duration.
                        packets = int(len(frames_thwc) * self.sample_rate / VIDEO_FPS / 1024)
                        audio = audio[:, : packets * 1024]
                    if info.num_samples > 1:
                        stem, suffix = os.path.splitext(info.save_result_path)
                        path = f"{stem}_{n}{suffix}" if n else info.save_result_path
                        self._save_video(path, frames_thwc, audio, VIDEO_FPS)
                        frames_thwc = audio = None
        return frames_thwc, audio, VIDEO_FPS

    def warmup(self):
        if not self.config["warmup"]:
            return
        logger.info("[Warmup] Starting MAGI-2 startup warmup")
        info = self.create_input_info({"task": "i2av", "prompt": "A golden retriever runs along a beach at sunset.", "seed": 0, "infer_steps": 1, "num_samples": 1})
        info.image_path = Image.new("RGB", tuple(reversed(info.size)))
        try:
            self._run_generation(info)
        finally:
            self.end_run()
            torch_device_module.empty_cache()
        logger.info("[Warmup] MAGI-2 warmup completed")

    def end_run(self):
        self.input_info = None
        clear_magi2_runtime_caches()
        super().end_run()

    def close(self):
        if hasattr(self, "model"):
            self.model.close()
        super().close()


class Magi2PreviewRunner(_Magi2Runner):
    """Runner for sand-ai/MAGI-2-preview (T2AV and TI2V)."""

    _WARMUP_PROMPTS = (
        "A golden retriever runs along a sunlit sandy beach at sunset, waves crashing softly.",
        "A red classic car drives smoothly down a misty mountain road surrounded by pine trees.",
    )

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        torch.set_float32_matmul_precision("high")
        self.sp_group: dist.ProcessGroup | None = None
        self.ep_group: dist.ProcessGroup | None = None
        self.cfg_group: dist.ProcessGroup | None = None
        self.cfg_rank = 0
        self.stage_offload = config["stage_offload"] and not config.get("cpu_offload", False)

        self.preview_model: Magi2PreviewModel | None = None
        self.refiner_model: Magi2RefinerModel | None = None
        self.text_encoder: Magi2Qwen35Encoder | None = None
        self.image_vae: Magi2WanImageVAE | None = None
        self.turbo_vae = None
        self.audio_vae = None
        self.scheduler: Magi2Scheduler | None = None

    def _init_parallel_groups(self) -> None:
        mesh = self.config.get("device_mesh")
        if self.config.get("seq_parallel", False):
            self.sp_group = mesh.get_group("seq_p")
        if self.config.get("cfg_parallel", False):
            self.cfg_group = mesh.get_group("cfg_p")
            self.cfg_rank = dist.get_rank(self.cfg_group)

        sp_size = 1 if self.sp_group is None else dist.get_world_size(self.sp_group)
        ep_size = self.config["ep_size"]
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

        logger.info(f"[magi2 rank={self.global_rank}] topology: world={self.world_size}, cfg={self.world_size // sp_size}, sp={sp_size}, ep={ep_size}")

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
        if self.config["load_refiner"]:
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
            skip_layer=self.config["text_encoder_skip_layer"],
            max_length=self.config["text_encoder_max_length"],
            cpu_offload=self.config["text_encoder_cpu_offload"],
        )

        if self.is_main_process:
            self.image_vae = Magi2WanImageVAE(
                vae_pth=self.config["video_vae_ckpt"],
                device=self.device,
                cpu_offload=self.config["vae_cpu_offload"] or self.config["use_turbo_vae"],
            )
            self.audio_vae = load_magi2_audio_vae(
                component_path=self.config["audio_vae_ckpt"],
                device=self.device,
                dtype=torch.float32,
                cpu_offload=self.config["vae_cpu_offload"],
            )

            self.sample_rate = self.audio_vae.sample_rate

        if self.config["use_turbo_vae"] and (self.is_main_process or self.config["vae_decode_parallel"]):
            self.turbo_vae = load_magi2_turbo_vae(
                component_path=self.config["turbo_vae_ckpt"],
                device=self.device,
                param_dtype=torch.bfloat16,
                cpu_offload=self.config["vae_cpu_offload"],
                use_compile=self.config["use_compile"],
            )

    def init_modules(self) -> None:
        self._init_parallel_groups()
        self.init_scheduler()
        self.load_model()

    def _encode_ref_images(
        self,
        image_path,
        *,
        preview_height: int,
        preview_width: int,
    ) -> tuple[torch.Tensor | None, list[tuple[int, int]], list[int]]:
        if not image_path:
            return None, [], []
        with sync_rank_errors("MAGI-2 reference image encoding"):
            if self.is_main_process:
                patches, latent_hw, counts = self.image_vae.encode_images(
                    _load_pil_images(image_path),
                    preview_height=preview_height,
                    preview_width=preview_width,
                )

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

    def _gather_cfg(self, pred: torch.Tensor):
        pair = pred.new_empty((2, *pred.shape))
        dist.all_gather_into_tensor(pair, pred.contiguous(), group=self.cfg_group)
        return pair.unbind(0)

    def _denoise_stage(
        self,
        model,
        prompt_embeds,
        neg_embeds,
        *,
        video_scale,
        audio_scale=1.0,
        skimmed_scale=None,
        ref_patches=None,
        ref_special=None,
        ref_latent_hw=(),
        ref_patch_counts=(),
    ):
        scheduler = self.scheduler
        audio_tokens = scheduler.audio_latents.shape[0] if scheduler.audio_latents is not None else 0
        use_guidance = neg_embeds is not None and (video_scale > 1.0 or (audio_tokens > 0 and audio_scale > 1.0))
        parallel_cfg = use_guidance and self.cfg_group is not None
        branches = (prompt_embeds, neg_embeds) if use_guidance else (prompt_embeds,)
        if parallel_cfg:
            branches = (branches[self.cfg_rank],)

        inputs = []
        for embeds in branches:
            layout, coords = self._build_packed_inputs(
                video_thw=scheduler.active_grid,
                audio_tokens=audio_tokens,
                text_tokens=embeds.shape[0],
                ref_latent_hw=ref_latent_hw,
                ref_patch_counts=ref_patch_counts,
            )
            inputs.append((embeds, layout, coords))

        def predict(branch, step_t):
            embeds, layout, coords = branch
            timestep = build_timesteps(layout=layout, video_t=step_t, audio_t=step_t) if model is self.preview_model else None
            return model(
                video_latents=scheduler.video_latents,
                audio_latents=scheduler.audio_latents,
                text_embeds=embeds,
                layout=layout,
                coords=coords,
                timestep=timestep,
                ref_patches=ref_patches,
                ref_special=ref_special,
            )

        for step_t in scheduler.timesteps:
            pred_v, pred_a = predict(inputs[0], step_t)
            if use_guidance:
                if parallel_cfg:
                    pred_v, uncond_v = self._gather_cfg(pred_v)
                    if pred_a is not None:
                        pred_a, uncond_a = self._gather_cfg(pred_a)
                else:
                    uncond_v, uncond_a = predict(inputs[1], step_t)
                pred_v = apply_guidance(latent=scheduler.video_latents, cond=pred_v, uncond=uncond_v, guidance_scale=video_scale, skimmed_scale=skimmed_scale)
                if pred_a is not None:
                    pred_a = apply_guidance(latent=scheduler.audio_latents, cond=pred_a, uncond=uncond_a, guidance_scale=audio_scale, skimmed_scale=skimmed_scale)
            scheduler.step(step_t, pred_v, pred_a)

    def _run_generation(self, input_info):
        target_h, target_w = input_info.size
        preview_h, preview_w = input_info.preview_size
        req_enable_refiner = input_info.enable_refiner and (target_h, target_w) != (preview_h, preview_w)
        if req_enable_refiner and self.refiner_model is None:
            raise ValueError("enable_refiner=True requires load_refiner=true at startup")
        prompt = input_info.prompt
        if not prompt.strip():
            raise ValueError("MAGI-2 requires a non-empty prompt")
        if input_info.task == "i2av":
            if not input_info.image_path:
                raise ValueError("MAGI-2 i2av requires image_path")
            prompt = ensure_figure_phrase(prompt)
        use_guidance = self.config["enable_cfg"] and (
            input_info.guidance_scale > 1.0 or (input_info.generate_audio and input_info.audio_guidance_scale > 1.0) or (req_enable_refiner and input_info.refiner_guidance_scale > 1.0)
        )

        torch_device_module.reset_peak_memory_stats(self.device)
        t_total_start = time.perf_counter()
        timings: dict[str, float] = {}
        swap_time = 0.0

        def _mark(name: str, t0: float) -> float:
            torch_device_module.synchronize(self.device)
            dt = time.perf_counter() - t0
            timings[name] = dt
            return time.perf_counter()

        t0 = time.perf_counter()
        if self.stage_offload and self.refiner_model is not None:
            self.refiner_model.offload_to_cpu()

        ref_patches, ref_latent_hw, ref_patch_counts = self._encode_ref_images(
            input_info.image_path if input_info.task == "i2av" else None,
            preview_height=preview_h,
            preview_width=preview_w,
        )
        prompt_embeds, neg_embeds, ref_special = self.text_encoder.encode(
            prompt=prompt,
            negative_prompt=input_info.negative_prompt,
            use_guidance=use_guidance,
            num_ref_images=len(ref_patch_counts),
        )
        t0 = _mark("text_encode", t0)

        if self.stage_offload:
            self.preview_model.load_to_device()
            swap_time += time.perf_counter() - t0
            t0 = time.perf_counter()

        preview_arch = self.preview_model.arch_config
        preview_thw = _latent_grid(height=preview_h, width=preview_w, frames=_MAGI2_BASE_FRAMES, vae_stride=preview_arch.vae_stride)
        audio_latent_fps = float(self.config.get("audio_latent_fps", AUDIO_LATENT_FPS))
        audio_tokens = round(MAGI2_CLIP_SECONDS * audio_latent_fps) if input_info.generate_audio else 0

        self.scheduler.init_preview(
            num_steps=input_info.infer_steps,
            preview_thw=preview_thw,
            video_channels=preview_arch.video_in_channels,
            audio_tokens=audio_tokens,
            audio_dim=AUDIO_LATENT_DIM,
            device=self.device,
            seed=input_info.seed,
        )

        self._denoise_stage(
            self.preview_model,
            prompt_embeds,
            neg_embeds,
            video_scale=input_info.guidance_scale,
            audio_scale=input_info.audio_guidance_scale,
            skimmed_scale=input_info.skimmed_guidance_scale if input_info.use_skimmed_guidance else None,
            ref_patches=ref_patches,
            ref_special=ref_special,
            ref_latent_hw=ref_latent_hw,
            ref_patch_counts=ref_patch_counts,
        )
        t0 = _mark("stage1_preview", t0)

        if req_enable_refiner:
            clear_magi2_runtime_caches()
            torch_device_module.empty_cache()
            assert self.refiner_model is not None
            if self.stage_offload:
                self.preview_model.offload_to_cpu()
                self.refiner_model.load_to_device()
                swap_time += time.perf_counter() - t0
                t0 = time.perf_counter()
            timings["stage_swap"] = swap_time

            refiner_arch = self.refiner_model.arch_config
            target_thw = _latent_grid(height=target_h, width=target_w, frames=_MAGI2_BASE_FRAMES, vae_stride=refiner_arch.vae_stride)
            self.scheduler.prepare_refiner_handoff(target_thw=target_thw, num_steps=input_info.refiner_steps, device=self.device)
            self._denoise_stage(self.refiner_model, prompt_embeds, neg_embeds, video_scale=input_info.refiner_guidance_scale)

            if self.stage_offload:
                self.refiner_model.offload_to_cpu()
            t0 = _mark("stage2_refiner", t0)

        clear_magi2_runtime_caches()
        torch_device_module.empty_cache()

        frames_thwc = None
        if self.turbo_vae is not None or self.is_main_process:
            t_lat, h_lat, w_lat = self.scheduler.active_grid
            video_grid = self.scheduler.video_latents.reshape(t_lat, h_lat, w_lat, -1).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
            if self.turbo_vae is not None:
                frames_thwc = self.turbo_vae.decode_to_uint8(video_grid, parallel=self.config["vae_decode_parallel"])
            else:
                if self.stage_offload:
                    self.preview_model.offload_to_cpu()
                frames_thwc = self.image_vae.decode_to_uint8(video_grid)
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

    def clear_warmup_state(self) -> None:
        clear_magi2_runtime_caches()
        self.end_run()
        torch_device_module.empty_cache()

    def warmup(self) -> None:
        if not self.config["warmup"]:
            return
        logger.info("[Warmup] Starting MAGI-2 startup warmup...")
        for task, prompt in zip(self.supported_tasks, self._WARMUP_PROMPTS, strict=True):
            info = self.create_input_info({"task": task, "seed": 0, "prompt": prompt, "infer_steps": 2, "refiner_steps": 1})
            if self.refiner_model is None:
                info.enable_refiner = False
            if task == "i2av":
                height, width = info.preview_size
                info.image_path = Image.new("RGB", (width, height))
            try:
                self._run_generation(info)
                if self.world_size > 1:
                    dist.barrier()
            finally:
                self.clear_warmup_state()

        if self.stage_offload:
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
