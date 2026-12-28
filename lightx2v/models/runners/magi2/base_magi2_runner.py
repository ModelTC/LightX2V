# SPDX-License-Identifier: Apache-2.0
"""Shared base runner and H.264/AAC MP4 muxing helpers for MAGI-2 and MAGI-2-preview."""

from __future__ import annotations

import os
from contextlib import contextmanager

import av
import torch
import torch.distributed as dist
from loguru import logger

from lightx2v.models.networks.magi2.kernels import clear_magi2_runtime_caches
from lightx2v.models.networks.magi2.output_spec import MAGI2_AUDIO_SAMPLE_RATE
from lightx2v.models.runners.base_runner import BaseRunner
from lightx2v.server.metrics import monitor_cli
from lightx2v.utils.audio_io import Audio
from lightx2v.utils.envs import GET_DTYPE, GET_RECORDER_MODE
from lightx2v.utils.parallel import get_rank_and_world_size
from lightx2v.utils.profiler import ProfilingContext4DebugL1, ProfilingContext4DebugL2
from lightx2v.utils.video_io import DEFAULT_X264_OPTIONS, add_x264_stream, atomic_video_output, write_video_chunks
from lightx2v_platform.base.global_var import AI_DEVICE
from lightx2v_platform.ops.magi2 import get_extension, select_runner_method

torch_device_module = getattr(torch, AI_DEVICE)


def save_av_mp4(
    *,
    frames_thwc: torch.Tensor,
    fps: float,
    audio_waveform: torch.Tensor | None,
    audio_sample_rate: int,
    output_path: str,
    video_codec_options: dict[str, str] | None = None,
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


class Magi2BaseRunner(BaseRunner):
    """Shared distributed setup, error propagation, warmup lifecycle, and MP4 output for MAGI-2 runners."""

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.param_dtype = GET_DTYPE()
        if self.param_dtype != torch.bfloat16:
            raise ValueError(f"MAGI-2 requires DTYPE=BF16, got {self.param_dtype}")

        torch.set_float32_matmul_precision("high")
        self.device = torch.device(AI_DEVICE, int(torch_device_module.current_device()))
        self.global_rank, self.world_size = get_rank_and_world_size()
        self.is_main_process = self.global_rank == 0

        self.sp_group: dist.ProcessGroup | None = None
        self.ep_group: dist.ProcessGroup | None = None
        self.cfg_group: dist.ProcessGroup | None = None
        self.host_group: dist.ProcessGroup | None = None
        self.cfg_p_size: int = 1
        self.cfg_rank: int = 0
        self.scheduler = None

    def get_output_extension(self, input_info) -> str:
        return ".mp4"

    def broadcast_rank0_object(self, fn, *, label: str):
        """Execute `fn` on rank 0 and broadcast its result, propagating any rank-0 exception to all ranks."""
        value = None
        error: Exception | None = None
        if self.is_main_process:
            try:
                value = fn()
            except Exception as exc:
                error = exc
        if self.world_size == 1:
            if error is not None:
                raise error
            return value
        box = [f"{type(error).__name__}: {error}", None] if error is not None else [None, value]
        dist.broadcast_object_list(box, src=0, group=self.host_group)
        err_msg, result = box
        if err_msg is not None:
            if error is not None:
                raise error
            raise RuntimeError(f"Rank 0 failed during {label}: {err_msg}")
        return result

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
        ep_size = int((self.config.get("parallel") or {}).get("ep_size", sp_size))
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

        create_host_group = get_extension("runner", "create_host_group")
        if create_host_group is not None:
            self.host_group = create_host_group(self.world_size)

        logger.info(f"[{self.config.get('model_cls', 'magi2')} rank={self.global_rank}] topology: world={self.world_size}, cfg={self.cfg_p_size}, sp={sp_size}, ep={ep_size}")

    def init_modules(self) -> None:
        self._init_parallel_groups()
        self.init_scheduler()
        with self._model_load_stage():
            self.load_model()

    @select_runner_method
    def _model_load_stage(self):
        return self._sync_stage("load_model")

    @contextmanager
    def _sync_stage(self, label: str):
        """Propagate local failures before any rank enters the next collective."""
        error: Exception | None = None
        try:
            yield
        except Exception as exc:
            error = exc
        if self.world_size > 1:
            errors: list[str | None] = [None] * self.world_size
            local_msg = None if error is None else f"rank {self.global_rank}: {type(error).__name__}: {error}"
            dist.all_gather_object(errors, local_msg, group=self.host_group)
            if error is not None:
                raise error
            failed = [msg for msg in errors if msg is not None]
            if failed:
                raise RuntimeError(f"Distributed {label} failed: " + "; ".join(failed))
        elif error is not None:
            raise error

    @select_runner_method
    def _run_and_sync(self, input_info):
        result = self._run_generation(input_info)
        if self.world_size > 1:
            dist.barrier()
        return result

    @select_runner_method
    def _save_on_main(self, save_output):
        if self.is_main_process:
            save_output()

    def run_pipeline(self, input_info):
        runner_name = self.__class__.__name__
        with ProfilingContext4DebugL1(
            "RUN pipeline",
            recorder_mode=GET_RECORDER_MODE(),
            metrics_func=monitor_cli.lightx2v_worker_request_duration,
            metrics_labels=[runner_name],
        ):
            if GET_RECORDER_MODE():
                monitor_cli.lightx2v_worker_request_count.inc()
            self.input_info = input_info
            try:
                frames_thwc, audio_waveform, fps = self._run_and_sync(input_info)

                # Silent requests may never initialize the audio codec.
                sample_rate = self.audio_vae.sample_rate if self.audio_vae is not None else MAGI2_AUDIO_SAMPLE_RATE
                if input_info.return_result_tensor:
                    result = (
                        {
                            "video": frames_thwc,
                            "audio": audio_waveform,
                            "fps": fps,
                            "sampling_rate": sample_rate,
                        }
                        if self.is_main_process
                        else {"video": None, "audio": None}
                    )
                    if GET_RECORDER_MODE():
                        monitor_cli.lightx2v_worker_request_success.inc()
                    return result

                out_path = input_info.save_result_path

                def save_output():
                    if not out_path:
                        return
                    with ProfilingContext4DebugL2("Finish Audio-Video Output"):
                        logger.info("🎬 Start to save video 🎬")
                        save_av_mp4(
                            frames_thwc=frames_thwc,
                            fps=fps,
                            audio_waveform=audio_waveform,
                            audio_sample_rate=sample_rate,
                            output_path=out_path,
                            video_codec_options=self.config.get("video_codec_options"),
                        )
                        self.record_output("video", out_path)
                    logger.info(f"✅ Video saved successfully to: {out_path} ✅")

                self._save_on_main(save_output)
                if GET_RECORDER_MODE():
                    monitor_cli.lightx2v_worker_request_success.inc()
                return {"video": None, "audio": None}
            finally:
                self.end_run()

    def _validate_warmup_support(self) -> None:
        model_cls = self.config.get("model_cls", "magi2")
        if self.config.get("lazy_load", False):
            raise NotImplementedError(f"{model_cls} warmup does not support lazy_load=true")
        if self.config.get("unload_modules", False):
            raise NotImplementedError(f"{model_cls} warmup does not support unload_modules=true")
        if self.config.get("cpu_offload", False):
            granularity = self.config.get("offload_granularity", "block")
            if granularity not in ("block", "model"):
                raise NotImplementedError(f"{model_cls} warmup does not support offload_granularity={granularity!r}")
        caching = self.config.get("feature_caching", "NoCaching")
        if caching != "NoCaching":
            raise NotImplementedError(f"{model_cls} warmup does not support feature_caching={caching!r}")

    def clear_warmup_state(self) -> None:
        """Clear request-scoped caches and scheduler state while preserving warm CUDA allocator blocks."""
        clear_magi2_runtime_caches()
        if self.scheduler is not None:
            self.scheduler.clear()
        self.input_info = None

    def run_warmup(self) -> None:
        raise NotImplementedError

    def warmup(self) -> None:
        if not self.config.get("warmup", False):
            return
        self._validate_warmup_support()
        model_cls = self.config.get("model_cls", "magi2")
        logger.info(f"[Warmup] Starting {model_cls} warmup...")
        fork_kwargs = {"devices": [self.device], "device_type": self.device.type} if self.device.type != "cpu" else {"devices": []}
        with ProfilingContext4DebugL1("Warmup"):
            try:
                with torch.random.fork_rng(**fork_kwargs):
                    self.run_warmup()
                    if self.world_size > 1:
                        dist.barrier()
            finally:
                self.clear_warmup_state()
        logger.info(f"[Warmup] {model_cls} warmup completed")
        self._maybe_freeze_gc()

    def end_run(self) -> None:
        # Also release request-scoped communication state if denoising was cancelled.
        clear_magi2_runtime_caches()
        if self.scheduler is not None:
            self.scheduler.clear()
        self.input_info = None
        super().end_run()
