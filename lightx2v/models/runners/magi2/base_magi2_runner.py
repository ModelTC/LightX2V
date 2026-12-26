# SPDX-License-Identifier: Apache-2.0
"""Shared base runner and H.264/AAC MP4 muxing helpers for MAGI-2 and MAGI-2-preview."""

from __future__ import annotations

import os
from fractions import Fraction

import av
import torch
import torch.distributed as dist
from loguru import logger

from lightx2v.models.networks.magi2.kernels import clear_magi2_runtime_caches
from lightx2v.models.runners.base_runner import BaseRunner
from lightx2v.server.metrics import monitor_cli
from lightx2v.utils.envs import GET_DTYPE, GET_RECORDER_MODE
from lightx2v.utils.ltx2_media_io import Audio, _prepare_audio_stream, _write_audio
from lightx2v.utils.profiler import ProfilingContext4DebugL1, ProfilingContext4DebugL2
from lightx2v.utils.video_io import DEFAULT_X264_OPTIONS, atomic_video_output
from lightx2v_platform.base.global_var import AI_DEVICE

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
    frames_np = frames_thwc.cpu().numpy() if isinstance(frames_thwc, torch.Tensor) else frames_thwc
    num_frames, height, width, _ = frames_np.shape
    if height % 2 or width % 2:
        raise ValueError(f"H.264 requires even dimensions, got {width}x{height}")

    fps_frac = Fraction(25, 2) if abs(fps - 12.5) < 1e-3 else Fraction(int(round(fps)), 1)

    with atomic_video_output(output_path) as temporary, av.open(temporary, mode="w") as container:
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


class Magi2BaseRunner(BaseRunner):
    """Shared distributed setup, error propagation, warmup lifecycle, and MP4 output for MAGI-2 runners."""

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.param_dtype = GET_DTYPE()
        if self.param_dtype != torch.bfloat16:
            raise ValueError(f"MAGI-2 requires DTYPE=BF16, got {self.param_dtype}")

        torch.set_float32_matmul_precision("high")
        self.device = torch.device(AI_DEVICE, int(torch_device_module.current_device()))
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.global_rank = dist.get_rank() if dist.is_initialized() else 0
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

        if self.world_size > 1:
            try:
                self.host_group = dist.new_group(backend="gloo")
            except Exception as exc:
                logger.warning(f"[magi2] could not create gloo host_group ({exc}); using default process group")
                self.host_group = None

        logger.info(f"[{self.config.get('model_cls', 'magi2')} rank={self.global_rank}] topology: world={self.world_size}, cfg={self.cfg_p_size}, sp={sp_size}, ep={ep_size}")

    def _host_barrier(self) -> None:
        if self.world_size <= 1:
            return
        if self.host_group is not None:
            dist.barrier(group=self.host_group)
        else:
            dist.barrier()

    def init_modules(self) -> None:
        self._init_parallel_groups()
        self.init_scheduler()
        error: Exception | None = None
        try:
            self.load_model()
        except Exception as exc:
            error = exc
        if self.world_size > 1:
            errors: list[str | None] = [None] * self.world_size
            local_msg = None if error is None else f"rank {self.global_rank}: {type(error).__name__}: {error}"
            dist.all_gather_object(errors, local_msg)
            if error is not None:
                raise error
            failed = [msg for msg in errors if msg is not None]
            if failed:
                raise RuntimeError("Distributed load_model failed: " + "; ".join(failed))
        elif error is not None:
            raise error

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
                frames_thwc, audio_waveform, fps = self._run_generation(input_info)
                if self.world_size > 1:
                    self._host_barrier()

                if input_info.return_result_tensor:
                    result = (
                        {
                            "video": frames_thwc,
                            "audio": audio_waveform,
                            "fps": fps,
                            "sampling_rate": int(self.config.get("audio_sampling_rate", 44100)),
                        }
                        if self.is_main_process
                        else {"video": None, "audio": None}
                    )
                    if GET_RECORDER_MODE():
                        monitor_cli.lightx2v_worker_request_success.inc()
                    return result

                out_path = input_info.save_result_path
                if self.is_main_process and out_path:
                    with ProfilingContext4DebugL2("Finish Audio-Video Output"):
                        logger.info("🎬 Start to save video 🎬")
                        save_av_mp4(
                            frames_thwc=frames_thwc,
                            fps=fps,
                            audio_waveform=audio_waveform,
                            audio_sample_rate=int(self.config.get("audio_sampling_rate", 44100)),
                            output_path=out_path,
                            video_codec_options=self.config.get("video_codec_options"),
                        )
                        self.record_output("video", out_path)
                    logger.info(f"✅ Video saved successfully to: {out_path} ✅")
                if self.world_size > 1:
                    self._host_barrier()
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
