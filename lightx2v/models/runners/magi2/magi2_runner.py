# SPDX-License-Identifier: Apache-2.0
"""Official MAGI-2 single-stage audio-video runner (T2AV, first-frame I2AV, multimodal references)."""

from __future__ import annotations

import base64
import io
import math
import os
from contextlib import suppress

import torch
import torch.distributed as dist
from PIL import Image
from loguru import logger

from lightx2v.common.request import get_input_value
from lightx2v.models.audio_encoders.hf.magi2 import Magi2EarVAE, load_magi2_ear_vae
from lightx2v.models.input_encoders.hf.magi2 import Magi2JointQwen35Encoder
from lightx2v.models.networks.magi2.infer.feature_caching.taylor_cache import Magi2TaylorCache
from lightx2v.models.networks.magi2.kernels import clear_magi2_runtime_caches
from lightx2v.models.networks.magi2.magi2_packing import (
    MAGI2_AUDIO_LATENT_FPS,
    MAGI2_FPS,
    MAGI2_TIME_POS_FPS,
    Magi2OfficialSequence,
    Magi2References,
    latent_lengths,
    resolve_wh,
    tail_frames,
)
from lightx2v.models.networks.magi2.model import Magi2Model
from lightx2v.models.networks.magi2.references import (
    load_image,
    load_reference_audio,
    parse_groups,
    prepare_reference_image,
    prepare_reference_video,
    split_groups,
)
from lightx2v.models.runners.magi2.base_magi2_runner import Magi2BaseRunner
from lightx2v.models.schedulers.magi2 import Magi2EulerScheduler
from lightx2v.models.video_encoders.hf.magi2 import Magi2WanImageVAE, load_magi2_turbo_vae
from lightx2v.server.metrics import monitor_cli
from lightx2v.utils.envs import DTYPE_MAP, GET_RECORDER_MODE
from lightx2v.utils.profiler import ProfilingContext4DebugL1, ProfilingContext4DebugL2
from lightx2v.utils.registry_factory import RUNNER_REGISTER


def _load_first_frame_image(image_input: str | Image.Image | None) -> Image.Image | None:
    if not image_input:
        return None
    if isinstance(image_input, str) and not os.path.isfile(image_input):
        raw = image_input.split(",", 1)[1] if image_input.startswith("data:") and "," in image_input else image_input
        image_input = Image.open(io.BytesIO(base64.b64decode(raw)))
    return load_image(image_input)


def _resolve_prompt(input_info) -> str:
    prompt_file = getattr(input_info, "prompt_file", "")
    if prompt_file:
        with open(prompt_file, encoding="utf-8") as f:
            return f.read().strip()
    return input_info.prompt


def _check_sparse_length(**segments: int) -> None:
    from lightx2v_kernel.nvidia.triton.sage_attn2_sparse import MAX_KV_TOKENS

    total = sum(segments.values())
    if total > MAX_KV_TOKENS:
        details = ", ".join(f"{name}={count}" for name, count in segments.items())
        raise ValueError(f"MAGI-2 sage_attn2_sparse token limit {MAX_KV_TOKENS} exceeded by {total - MAX_KV_TOKENS} tokens ({total} total, {details})")


@RUNNER_REGISTER("magi2")
class Magi2Runner(Magi2BaseRunner):
    """High-performance single-stage runner for official sand-ai/MAGI-2 (T2AV / I2AV / Multimodal References)."""

    # Representative (seconds, aspect_ratio, size) shapes: distinct duration and spatial geometry on round 1 vs round 2
    # so DiT generalizes sequence length dynamically and all 8 parallel TurboVAE ranks execute on round 2 (>= 10s).
    _WARMUP_SHAPES = (
        (2.0, "1:1", ()),
        (10.0, "16:9", ()),
    )
    # Single-line prompts with distinct token lengths covering both odd and 16-aligned SP token counts during warmup.
    _WARMUP_PROMPTS = (
        "A sunlit sandy beach at sunset.",
        "A golden retriever sprints across wet sand along a wide ocean shoreline at golden hour while gentle waves break softly against the rocky coast, warm amber sunlight shimmering across shallow tidal pools and drifting sea mist while seabirds glide smoothly through the glowing evening sky above distant cliffs, tall swaying coastal grass, weathered wooden pier pilings, and softly rolling turquoise surf stretching steadily over calm coastal water toward the quiet distant horizon under glowing warm amber clouds.",
    )
    _WARMUP_STEP_COUNT = 1

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.model: Magi2Model | None = None
        self.text_encoder: Magi2JointQwen35Encoder | None = None
        self.video_vae: Magi2WanImageVAE | None = None
        self.turbo_vae = None
        self.audio_vae: Magi2EarVAE | None = None
        self.scheduler: Magi2EulerScheduler | None = None

    @property
    def _is_video_decode_rank(self) -> bool:
        return self.is_main_process or bool(self.config.get("vae_decode_parallel", True))

    def init_scheduler(self) -> None:
        self.scheduler = Magi2EulerScheduler(self.config)
        if self.model is not None:
            self.model.set_scheduler(self.scheduler)

    @ProfilingContext4DebugL2("Load models")
    def load_model(self) -> None:
        self.model = Magi2Model(
            model_path=self.config["base_ckpt"],
            config=self.config,
            device=self.device,
            param_dtype=self.param_dtype,
            sp_group=self.sp_group,
            ep_group=self.ep_group,
        )
        self.text_encoder = Magi2JointQwen35Encoder(
            checkpoint_dir=self.config["text_encoder_ckpt"],
            device=self.device,
            param_dtype=self.param_dtype,
            cpu_offload=bool(self.config.get("text_encoder_cpu_offload", True)),
            quant_scheme=self.config.get("text_encoder_quant_scheme"),
            pin_cpu_weights=self.config.get("pin_cpu_weights", True),
        )

        vae_offload = bool(self.config.get("vae_cpu_offload", True))
        if self._is_video_decode_rank:
            vae_dtype = self.config.get("vae_dtype") or self.param_dtype
            self.video_vae = Magi2WanImageVAE(
                vae_pth=self.config["video_vae_ckpt"],
                device=self.device,
                dtype=DTYPE_MAP[vae_dtype] if isinstance(vae_dtype, str) else vae_dtype,
                cpu_offload=vae_offload or bool(self.config.get("use_turbo_vae", True)),
            )

        if self.config.get("use_turbo_vae", True) and self._is_video_decode_rank:
            self.turbo_vae = load_magi2_turbo_vae(
                component_path=self.config["turbo_vae_ckpt"],
                device=self.device,
                param_dtype=self.param_dtype,
                cpu_offload=bool(self.config.get("vae_cpu_offload", True)),
                use_compile=bool(self.config.get("use_compile", False)),
                compile_backend=str(self.config.get("compile_backend", "default")),
                compile_options=self.config.get("compile_options"),
            )

    def _get_audio_vae(self) -> Magi2EarVAE:
        # Silent requests with no audio references never need the audio codec.
        if self.audio_vae is None:
            self.audio_vae = load_magi2_ear_vae(
                model_dir=self.config["audio_vae_ckpt"],
                stats_path=self.config["audio_latent_stats_path"],
                device=self.device,
                cpu_offload=bool(self.config.get("vae_cpu_offload", True)),
            )
        return self.audio_vae

    def _encode_media_conditions(
        self,
        *,
        image_input,
        groups: list[dict],
        width: int,
        height: int,
        sparse_lengths: dict[str, int] | None = None,
    ) -> dict:
        def _encode_rank0() -> dict:
            images, videos, audios, parents = split_groups(groups)
            own_track = [p >= 0 and path == videos[p] for path, p in zip(audios, parents)]

            first_frame = None
            pil_image = _load_first_frame_image(image_input)
            if pil_image is not None:
                assert self.video_vae is not None
                first_frame = self.video_vae.encode_first_frame(pil_image, width=width, height=height)

            ref_audios = []
            if audios:
                codec = self._get_audio_vae()
                ref_audios = [codec.encode(torch.from_numpy(load_reference_audio(path, own_track=own))) for path, own in zip(audios, own_track)]

            ref_images = []
            ref_videos = []
            if images or videos:
                assert self.video_vae is not None
                ref_images = [self.video_vae.encode_frames(prepare_reference_image(p)) for p in images]
                ref_videos = [self.video_vae.encode_frames(prepare_reference_video(p)) for p in videos]

            # Reference lengths are now exact. Reject before broadcasting latents and packing GPU buffers.
            if sparse_lengths is not None and groups:
                _check_sparse_length(
                    **sparse_lengths,
                    ref_audio=sum(t.shape[0] for t in ref_audios),
                    ref_images=sum(math.prod(t.shape[1:]) for t in ref_images),
                    ref_videos=sum(math.prod(t.shape[1:]) for t in ref_videos),
                )

            return {
                "audio_parents": parents,
                "first_frame": first_frame,
                "ref_audios": ref_audios,
                "ref_images": ref_images,
                "ref_videos": ref_videos,
            }

        return self.broadcast_rank0_object(_encode_rank0, label="media condition encoding")

    def create_input_info(self, request_data):
        info = super().create_input_info(request_data)
        if info.task == "i2av" and (not info.image_path or (isinstance(info.image_path, str) and not info.image_path.strip())):
            raise ValueError("MAGI-2 i2av requires a first-frame image in image_path")
        # Like an explicit aspect ratio, a new resolution supersedes the deployment's default size.
        if "resolution" in request_data and "size" not in request_data:
            info.size = []
        return info

    def _run_generation(self, input_info, *, override_steps: int | None = None):
        assert self.model is not None and self.text_encoder is not None and self.scheduler is not None

        prompt = _resolve_prompt(input_info)
        if not prompt.strip():
            raise ValueError("MAGI-2 requires a non-empty prompt")

        width, height = resolve_wh(resolution=input_info.resolution, aspect_ratio=input_info.aspect_ratio, size=input_info.size)
        fps = input_info.fps
        seconds = float(input_info.seconds)
        arch = self.model.arch_config
        stride_t, stride_h, stride_w = arch.vae_stride
        video_t_len, audio_len = latent_lengths(seconds, stride=stride_t, fps=fps)
        if not input_info.generate_audio:
            audio_len = 0

        grid = (video_t_len, height // stride_h, width // stride_w)
        sparse_lengths = None
        if self.config.get("attn_type") == "sage_attn2_sparse":
            sparse_lengths = {"video": math.prod(grid), "audio": audio_len}
            _check_sparse_length(**sparse_lengths)
        steps = int(override_steps if override_steps is not None else input_info.infer_steps)
        cache = Magi2TaylorCache(self.config.get("taylor_skip_steps", []) if override_steps is None else [], steps)
        video_shift = float(input_info.video_shift)
        audio_shift = float(input_info.audio_shift)
        seed = int(input_info.seed)
        video_decoder = input_info.video_decoder
        if video_decoder == "turbo":
            # Reject a disabled decoder on every rank before entering the encoder collectives.
            if not self.config.get("use_turbo_vae", True) or (self._is_video_decode_rank and self.turbo_vae is None):
                raise ValueError("video_decoder='turbo' requested, but TurboVAE was not loaded at startup")

        groups = parse_groups(input_info.reference_groups)
        image_input = getattr(input_info, "image_path", "")

        # 1-2. Encode prompt + multimodal references on rank 0 -> broadcast.
        with ProfilingContext4DebugL2("Run Encoders"):
            with ProfilingContext4DebugL1(
                "Run Text Encoder",
                recorder_mode=GET_RECORDER_MODE(),
                metrics_func=monitor_cli.lightx2v_run_text_encode_duration,
                metrics_labels=["Magi2Runner"],
            ):
                text_embeds = self.text_encoder.encode(prompt, groups)
                if sparse_lengths is not None:
                    sparse_lengths["text"] = text_embeds.shape[0]
                    _check_sparse_length(**sparse_lengths)

            with ProfilingContext4DebugL1(
                "Run VAE Encoder",
                recorder_mode=GET_RECORDER_MODE(),
                metrics_func=monitor_cli.lightx2v_run_vae_encoder_image_duration,
                metrics_labels=["Magi2Runner"],
            ):
                cond = self._encode_media_conditions(image_input=image_input, groups=groups, width=width, height=height, sparse_lengths=sparse_lengths)

        refs = Magi2References(
            audios=[t.to(self.device) for t in cond["ref_audios"]],
            images=[t.to(self.device) for t in cond["ref_images"]],
            videos=[t.to(self.device) for t in cond["ref_videos"]],
            audio_parents=cond["audio_parents"],
        )
        sp_size = 1 if self.sp_group is None else dist.get_world_size(self.sp_group)
        sp_rank = 0 if self.sp_group is None else dist.get_rank(self.sp_group)

        seq = Magi2OfficialSequence(
            grid=grid,
            audio_len=audio_len,
            text=text_embeds,
            refs=refs,
            device=self.device,
            sp_size=sp_size,
            sp_rank=sp_rank,
            fps=fps,
            stride=stride_t,
            time_channel_dim=arch.time_channel_dim,
            audio_latent_fps=float(self.config.get("audio_latent_fps", MAGI2_AUDIO_LATENT_FPS)),
            time_pos_fps=float(self.config.get("time_pos_fps", MAGI2_TIME_POS_FPS)),
        )
        logger.info(
            f"[magi2] {width}x{height} at {fps:g} fps, {video_t_len} video / {audio_len} audio / {text_embeds.shape[0]} text ({seq.valid} valid, {seq.total} padded tokens), steps={steps}, seed={seed}"
        )

        first_frame_latent = None if cond["first_frame"] is None else cond["first_frame"].to(self.device)
        self.scheduler.init_request(
            num_steps=steps,
            video_thw=grid,
            video_channels=arch.video_in_channels,
            audio_tokens=audio_len,
            audio_dim=arch.audio_in_channels,
            device=self.device,
            seed=seed,
            video_shift=video_shift,
            audio_shift=audio_shift,
            first_frame_latent=first_frame_latent,
        )

        # 3. Euler denoising loop (no CFG, dual video/audio shifts, clean first-frame hold).
        with ProfilingContext4DebugL2("Run DiT"):
            for step_idx in range(steps):
                with ProfilingContext4DebugL1(
                    "Run Dit every step",
                    recorder_mode=GET_RECORDER_MODE(),
                    metrics_func=monitor_cli.lightx2v_run_per_step_dit_duration,
                    metrics_labels=[step_idx + 1, steps],
                ):
                    self.check_stop()
                    logger.info(f"==> step_index: {step_idx + 1} / {steps}")

                    with ProfilingContext4DebugL1("step_pre"):
                        video_t, audio_t = self.scheduler.prepare_step(step_idx)

                    with ProfilingContext4DebugL1("🚀 infer_main"):
                        if step_idx in cache.skip:
                            logger.info(f"[magi2] Taylor cache step {step_idx + 1}/{steps}")
                            pred_v, pred_a = cache.predict(step_idx, self.scheduler.video_ts, self.scheduler.audio_ts)
                        else:
                            pred_v, pred_a = self.model.infer(
                                seq=seq,
                                video_tokens=self.scheduler.video_latents,
                                video_t_per_frame=video_t,
                                audio_tokens=self.scheduler.audio_latents,
                                audio_t=audio_t,
                            )
                            cache.record(step_idx, pred_v, pred_a)

                    with ProfilingContext4DebugL1("step_post"):
                        self.scheduler.step(step_idx, pred_v, pred_a)
        del seq
        clear_magi2_runtime_caches()

        # 4-5. Decode Video (TurboVAED / Wan2.2 VAE) and Audio (εar-VAE).
        t_lat, h_lat, w_lat = grid
        assert self.scheduler.video_latents is not None
        video_grid_5d = self.scheduler.video_latents.reshape(t_lat, h_lat, w_lat, -1).permute(3, 0, 1, 2).unsqueeze(0).contiguous()

        with ProfilingContext4DebugL1(
            "Run VAE Decoder",
            recorder_mode=GET_RECORDER_MODE(),
            metrics_func=monitor_cli.lightx2v_run_vae_decode_duration,
            metrics_labels=["Magi2Runner"],
        ):
            with ProfilingContext4DebugL1("Run Video VAE Decoder"):
                frames_thwc = None
                if self._is_video_decode_rank:
                    decoder = self.turbo_vae if video_decoder == "turbo" else self.video_vae
                    assert decoder is not None
                    parallel = bool(self.config.get("vae_decode_parallel", True))
                    if video_decoder == "turbo" and self.config.get("magi2_direct_video_output", False):
                        frames_thwc = decoder.decode_to_uint8(video_grid_5d, parallel=parallel, owned_output=True, repeat_last_frame=bool(tail_frames(fps)))
                    else:
                        frames_thwc = decoder.decode_to_uint8(video_grid_5d, parallel=parallel)
                        if frames_thwc is not None:
                            if tail_frames(fps):
                                frames_thwc = torch.cat([frames_thwc, frames_thwc[-1:]], dim=0)
                            elif input_info.return_result_tensor and video_decoder == "turbo":
                                # The decoder reuses its pinned output buffer on the next request.
                                frames_thwc = frames_thwc.clone()

            audio_waveform = None
            with ProfilingContext4DebugL1("Run Audio VAE Decoder"):
                if self.is_main_process and self.scheduler.audio_latents is not None and self.scheduler.audio_latents.numel() > 0:
                    audio_waveform = self._get_audio_vae().decode(self.scheduler.audio_latents)

        return frames_thwc, audio_waveform, fps

    def _resolve_warmup_shapes(self) -> list[tuple[float, str, tuple[int, ...]]]:
        short_sec, short_ar, _ = self._WARMUP_SHAPES[0]
        full_sec, default_ar, _ = self._WARMUP_SHAPES[1]
        cfg_sec = float(get_input_value(self.config, "seconds", full_sec))
        cfg_ar = str(get_input_value(self.config, "aspect_ratio", default_ar))
        cfg_size = tuple(int(v) for v in get_input_value(self.config, "size", []))
        round1_ar = default_ar if (cfg_ar == short_ar and not cfg_size) else short_ar
        # Cover the same number of video frames on all eight parallel TurboVAE ranks at either rate.
        if self.config.get("vae_decode_parallel", True) and get_input_value(self.config, "video_decoder", "turbo") == "turbo":
            full_sec *= MAGI2_FPS / get_input_value(self.config, "fps", MAGI2_FPS)
        return [
            (short_sec, round1_ar, ()),
            (max(cfg_sec, full_sec), cfg_ar, cfg_size),
        ]

    def _prepare_warmup_inputs(self, warmup_index: int, shape: tuple[float, str, tuple[int, ...]], task: str):
        seconds, aspect_ratio, size = shape
        req_data = {
            "task": task,
            "seed": 0,
            "prompt": self._WARMUP_PROMPTS[warmup_index],
            "seconds": seconds,
            "aspect_ratio": aspect_ratio,
            "size": list(size),
            "generate_audio": bool(get_input_value(self.config, "generate_audio", True)),
            "video_decoder": str(get_input_value(self.config, "video_decoder", "turbo")),
            "return_result_tensor": True,
        }
        if task == "i2av":
            width, height = resolve_wh(resolution=get_input_value(self.config, "resolution", "720p"), aspect_ratio=aspect_ratio, size=size)
            req_data["image_path"] = Image.new("RGB", (width, height), color=0)
        return self.create_input_info(req_data)

    def run_warmup(self) -> None:
        configured_task = self.config.get("task")
        warmup_task = configured_task if configured_task in ("t2av", "i2av") else "i2av"
        shapes = self._resolve_warmup_shapes()
        for warmup_index, shape in enumerate(shapes):
            seconds, aspect_ratio, size = shape
            logger.info(f"[Warmup] magi2 round {warmup_index + 1}/{len(shapes)}: task={warmup_task} seconds={seconds} aspect_ratio={aspect_ratio} size={list(size)}")
            info = self._prepare_warmup_inputs(warmup_index, shape, warmup_task)
            try:
                self._run_generation(info, override_steps=self._WARMUP_STEP_COUNT)
                if self.world_size > 1:
                    dist.barrier()
            finally:
                self.clear_warmup_state()

    def close(self) -> None:
        clear_magi2_runtime_caches()
        if self.model is not None:
            with suppress(Exception):
                self.model.close()
        if self.turbo_vae is not None:
            with suppress(Exception):
                self.turbo_vae.close()
        super().close()
