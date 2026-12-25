import os
import tempfile
import time
from contextlib import closing
from fractions import Fraction
from itertools import islice, repeat
from pathlib import Path
from typing import ClassVar

import av
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from loguru import logger

from lightx2v.common.kvcache.manager import KVCacheManager
from lightx2v.common.kvcache.relayvsr import FrameRingHostBuffer
from lightx2v.models.networks.relayvsr.attention import LOCAL_ATTENTION_BACKENDS
from lightx2v.models.networks.relayvsr.geometry import RelayVSRGeometry
from lightx2v.models.networks.relayvsr.model import RelayVSRModel
from lightx2v.models.runners.default_runner import DefaultRunner
from lightx2v.models.schedulers.relayvsr.scheduler import RelayVSRScheduler
from lightx2v.utils.envs import GET_DTYPE
from lightx2v.utils.image_io import save_rgb_image
from lightx2v.utils.input_info import SRState
from lightx2v.utils.profiler import ProfilingContext4DebugL1, no_sync_profiling
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v.utils.utils import mux_audio_from_video
from lightx2v_platform.base.global_var import AI_DEVICE

from .video_io import AsyncVideoWriter, prefetch_frames


def validate_config(config):
    backend = config.get("attention_backend", "triton")
    if backend not in LOCAL_ATTENTION_BACKENDS:
        raise ValueError(f"RelayVSR attention_backend must be one of {LOCAL_ATTENTION_BACKENDS}, got {backend!r}")
    if config.get("cpu_offload", False) and config.get("offload_granularity", "block") != "block":
        raise ValueError("RelayVSR supports block weight offload only")
    parallel = config.get("parallel") or {}
    if parallel.get("seq_p_size", 1) not in (1, 2):
        raise ValueError("RelayVSR sequence parallelism supports 1 or 2 GPUs")
    for key, default, minimum in (("clip_len", 16, 2), ("queue_size", 16, 1), ("encoder_threads", 16, 1)):
        if config.get(key, default) < minimum:
            raise ValueError(f"RelayVSR {key} must be >= {minimum}")


class RelayVSRRunner(DefaultRunner):
    """Shared streaming lifecycle; registered subclasses fix the checkpoint geometry."""

    input_info_state = SRState

    geometry: ClassVar[RelayVSRGeometry]

    _WARMUP_SHAPES = ((768, 1024), (768, 1344))
    _WARMUP_PROMPTS = ()

    def __init__(self, config):
        if config.get("native_scale", self.geometry.scale) != self.geometry.scale:
            raise ValueError(f"{config['model_cls']} requires native_scale={self.geometry.scale}")
        for key, value in (("infer_steps", 1), ("guidance_scale", 1.0), ("enable_cfg", False), ("fps", None)):
            config.setdefault(key, value)
        validate_config(config)
        super().__init__(config)
        if AI_DEVICE != "cuda" or not torch.get_device_module(torch.device(AI_DEVICE)).is_available() or GET_DTYPE() not in (torch.bfloat16, torch.float16):
            raise ValueError("RelayVSR local attention requires a CUDA-compatible accelerator with BF16 or FP16")
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.wan_cache = None
        self.wan_kv_host = FrameRingHostBuffer() if config.get("cpu_offload", False) else None
        self.main_rank = not dist.is_initialized() or dist.get_rank() == 0
        self.seq_p_group = config["device_mesh"].get_group(mesh_dim="seq_p") if config.get("seq_parallel", False) else None
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        if world_size != (config.get("parallel") or {}).get("seq_p_size", 1):
            raise ValueError("RelayVSR world size must equal parallel.seq_p_size")

    def init_scheduler(self):
        self.scheduler = RelayVSRScheduler(self.config, self.geometry)

    @torch.no_grad()
    def init_modules(self):
        started = time.perf_counter()
        self.model = RelayVSRModel(self.config, self.geometry, self.seq_p_group)
        self.model.set_scheduler(self.scheduler)
        torch.cuda.synchronize()
        self.config.lock()
        logger.info("{} native {}x model loaded in {:.2f}s", self.config["model_cls"], self.geometry.scale, time.perf_counter() - started)

    @torch.no_grad()
    def run_warmup(self):
        if self.config["task"] != "sr":
            raise NotImplementedError("RelayVSR warmup supports the native SR runner only")
        if self.config.get("lazy_load", False):
            raise NotImplementedError("RelayVSR warmup does not support lazy loading")
        started = time.perf_counter()
        # Fill the causal Wan cache and overwrite every slot once. The Flash model's
        # condition, first-frame and history branches follow the normal stream.
        references = 2 * self.model.wan_config["temporal_context_frames"]
        frames = (references - 1) * (self.config.get("clip_len", 16) - 1) + 1
        for height, width in self._WARMUP_SHAPES:
            frame = prediction = pixels = None
            logger.info("RelayVSR warmup: {}x{}, {} reference frames", height, width, references)
            try:
                frame = self._prepare_warmup_inputs(height, width)
                with closing(self.restore_frames(repeat(frame, frames), 42)) as predictions:
                    for prediction in predictions:
                        for scale in (2, 4) if self.geometry.scale == 4 else (2,):
                            pixels = self.postprocess(prediction, (height * scale, width * scale))
                torch.cuda.synchronize()
            finally:
                frame = prediction = pixels = None
                self.input_info = None
        logger.info("RelayVSR warmup cost {:.2f}s", time.perf_counter() - started)
        self._maybe_freeze_gc()

    def _prepare_warmup_inputs(self, height, width):
        return torch.zeros((3, height, width), dtype=torch.uint8, pin_memory=True)

    def create_input_info(self, request_data):
        info = super().create_input_info(request_data)
        if not info.size:
            self.geometry.validate_sr_ratio(info.sr_ratio)
        return info

    def output_size(self, input_info, height, width):
        return self.geometry.output_size(input_info, height, width)

    def preprocess(self, frame):
        height, width = frame.shape[-2:]
        x = frame[None].to(self.device, non_blocking=frame.is_pinned()).to(GET_DTYPE())
        x = x.div(127.5).sub(1.0)
        padded_height, padded_width = self.geometry.padded_size(height, width)
        return F.pad(x, (0, padded_width - width, 0, padded_height - height), mode="replicate")

    @staticmethod
    def postprocess(prediction, target):
        if prediction.shape[-2:] != target:
            prediction = F.interpolate(prediction.float().clamp(-1, 1), size=target, mode="bicubic", align_corners=False, antialias=True)
        return prediction[0].add(1).mul_(127.5).clamp_(0, 255).to(torch.uint8).permute(1, 2, 0).contiguous()

    def init_run(self, height, width, seed):
        resolution = (height, width)
        height, width = self.geometry.padded_size(height, width)
        self.scheduler.prepare(seed, self.device)
        wan = self.model.wan_config
        offload = self.model.wan_weights.offload
        self.wan_cache_manager = KVCacheManager(
            {
                "num_layers": 2 if offload else wan["num_layers"],
                "num_heads": wan["num_attention_heads"],
                "dim": wan["num_attention_heads"] * wan["attention_head_dim"],
            },
            device=self.device,
        )
        self.wan_cache = self.wan_cache_manager.create_self_attn_kv_cache(
            "wan",
            (height // self.geometry.wan_stride) * (width // self.geometry.wan_stride) * wan["temporal_context_frames"],
            kv_cache_scheme="frame_ring",
            num_heads=wan["num_attention_heads"] // self.model.parallel.size,
        )
        if offload:
            self.wan_cache.offload(wan["num_layers"], wan["temporal_context_frames"], host_buffer=self.wan_kv_host, resolution=resolution)
        self.flash_model_cache_manager = KVCacheManager({"num_layers": 10, "num_heads": 2, "dim": 128}, device=self.device)
        flash_model_heads = 2 if self.model.flash_model_transformer.query_parallel else 2 // self.model.parallel.size
        self.flash_model_history = self.flash_model_cache_manager.create_self_attn_kv_cache(
            "flash_model_video", (height // self.geometry.latent_stride) * (width // self.geometry.latent_stride), kv_cache_scheme="static", num_heads=flash_model_heads
        )
        self.reference_count = 0

    def end_run(self):
        if self.wan_cache is not None:
            self.wan_cache.close()
        self.scheduler.clear()
        self.model.clear()
        self.wan_cache = self.flash_model_history = None
        self.wan_cache_manager = self.flash_model_cache_manager = None

    def close(self):
        if self.wan_cache is not None:
            self.end_run()
        if self.wan_kv_host is not None:
            self.wan_kv_host.close()
        super().close()

    def reference(self, frame):
        lr = self.preprocess(frame)
        self.scheduler.prepare_latents(*lr.shape[-2:], self.device)
        self.scheduler.step_pre(0)
        self.model.infer(self.scheduler, lr, self.wan_cache, self.reference_count)
        self.scheduler.step_post()
        self.reference_count += 1
        latent = self.scheduler.latents[:, :, 0].to(GET_DTYPE())
        return self.model.flash_model_prepare_condition(latent)

    def restore_frames(self, source, seed):
        """Yield cropped native predictions; overlapping endpoints are emitted once."""
        iterator = iter(source)
        first = next(iterator, None)
        if first is None:
            raise ValueError("RelayVSR cannot restore an empty stream")
        shape = first.shape
        height, width = shape[-2:]
        try:
            self.init_run(height, width, seed)
            start_condition = self.reference(first)
            first_window = True
            start = first
            while True:
                window = [start, *islice(iterator, self.config.get("clip_len", 16) - 1)]
                if any(frame.shape != shape for frame in window):
                    raise ValueError("All RelayVSR input frames must have the same dimensions")
                if len(window) == 1 and not first_window:
                    return
                self.check_stop()
                end_condition = self.reference(window[-1]) if len(window) > 1 else start_condition
                conditions = [(torch.cat((a[0], b[0]), 0), torch.cat((a[1], b[1]), 0)) for a, b in zip(start_condition, end_condition)]
                self.flash_model_history.reset()
                for offset, frame in enumerate(window):
                    self.check_stop()
                    lr = self.preprocess(frame)
                    output = self.model.flash_model_decode(lr, conditions, self.flash_model_history, offset)
                    if first_window or offset > 0:
                        yield output[..., : height * self.geometry.scale, : width * self.geometry.scale]
                first_window = False
                start, start_condition = window[-1], end_condition
                if len(window) < self.config.get("clip_len", 16):
                    return
        finally:
            self.end_run()

    @torch.no_grad()
    @ProfilingContext4DebugL1("🚀 RUN pipeline")
    def run_pipeline(self, input_info):
        if bool(input_info.image_path) == bool(input_info.video_path):
            raise ValueError("RelayVSR requires exactly one image_path or video_path")
        if input_info.return_result_tensor and input_info.video_path:
            raise ValueError("RelayVSR streams videos to save_result_path; returning a whole video tensor is unsupported")
        if not input_info.save_result_path and not input_info.return_result_tensor:
            raise ValueError("RelayVSR requires save_result_path")
        self.input_info = input_info
        if input_info.video_path:
            return self.run_video(input_info)
        return self.run_image(input_info)

    def run_image(self, input_info):
        with Image.open(input_info.image_path) as image:
            frame = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1).contiguous()
        target = self.output_size(input_info, *frame.shape[-2:])
        with closing(self.restore_frames([frame], input_info.seed)) as predictions:
            prediction = next(predictions)
        if input_info.return_result_tensor:
            pixels = self.postprocess(prediction, target).cpu()
            return {"images": pixels[None].float().div_(255)}
        if self.main_rank:
            path = input_info.save_result_path
            method = self.config.get("save_image_method", "opencv")
            with no_sync_profiling(), ProfilingContext4DebugL1(f"Save Image ({method}): {path}", time_unit="ms"):
                pixels = self.postprocess(prediction, target).cpu()
                save_rgb_image(pixels.numpy(), path, method)
        return {"images": None}

    def run_video(self, input_info):
        source, destination = Path(input_info.video_path), Path(input_info.save_result_path)
        if source.resolve() == destination.resolve():
            raise ValueError("RelayVSR output must differ from its source video")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        writer = None
        output_frames = 0
        try:
            if self.main_rank:
                fd, temporary = tempfile.mkstemp(prefix=".relayvsr-", suffix=destination.suffix or ".mp4", dir=destination.parent)
                os.close(fd)
            with av.open(str(source)) as container:
                if not container.streams.video:
                    raise ValueError("RelayVSR input contains no video stream")
                stream = container.streams.video[0]
                stream.thread_type = "AUTO"
                fps = Fraction(str(self.config["fps"])) if self.config.get("fps") is not None else stream.average_rate
                if fps is None or fps <= 0:
                    raise ValueError("Cannot determine source FPS; set startup fps explicitly")
                input_height, input_width = stream.height, stream.width
                target = self.output_size(input_info, input_height, input_width)
                # Fractional ratios may produce odd dimensions; YUV420 needs even sizes.
                target = tuple(max(2, size // 2 * 2) for size in target)
                input_info.output_fps = float(fps)
                if self.main_rank:
                    writer = AsyncVideoWriter(temporary, fps, self.config)
                with closing(prefetch_frames(container, self.config.get("clip_len", 16))) as frames, closing(self.restore_frames(frames, input_info.seed)) as predictions:
                    for prediction in predictions:
                        if self.main_rank:
                            pixels = self.postprocess(prediction, target)
                            writer.submit(pixels)
                        output_frames += 1
                        if self.main_rank and output_frames % 30 == 0:
                            logger.info("RelayVSR: {} frames written to encoder queue", output_frames)
            if writer is not None:
                writer.close()
            if self.main_rank:
                if mux_audio_from_video(str(source), temporary, prefer_copy=True, trim_to_shortest=False) is None:
                    raise RuntimeError("RelayVSR could not mux the source audio")
                os.replace(temporary, destination)
                temporary = None
                logger.info("RelayVSR video saved to: {}", destination.resolve())
            return {"video": None}
        finally:
            if writer is not None and temporary is not None:
                try:
                    writer.close()
                except (RuntimeError, ValueError, OSError):
                    logger.exception("RelayVSR encoder cleanup failed")
            if temporary is not None:
                Path(temporary).unlink(missing_ok=True)


@RUNNER_REGISTER("relayvsr_x4")
class RelayVSRX4Runner(RelayVSRRunner):
    """Native 4x inference, followed by the existing optional output resizing."""

    geometry = RelayVSRGeometry(4)


@RUNNER_REGISTER("relayvsr_x2")
class RelayVSRX2Runner(RelayVSRRunner):
    """Native 2x inference, followed by optional output resizing."""

    geometry = RelayVSRGeometry(2)
    _WARMUP_SHAPES = ((768, 1024), (768, 1344))
