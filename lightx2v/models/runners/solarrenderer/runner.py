"""SolarRenderer's native CLI/HTTP runner, sharing H3 encoders and DiT operators."""

import gc
import math
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from loguru import logger

from lightx2v.models.input_encoders.hf.minimax_h3 import MiniMaxH3Qwen3VLTextEncoder
from lightx2v.models.networks.minimax_h3.packing import FRAMES_PER_CHUNK, LATENTS_PER_CHUNK, video_latent_num_frames
from lightx2v.models.networks.minimax_h3.packing_ref2av import MiniMaxH3PreparedReference, decode_reference_video, resample_reference_frames
from lightx2v.models.networks.minimax_h3.solarrenderer.model import SolarModel
from lightx2v.models.runners.default_runner import DefaultRunner
from lightx2v.models.schedulers.solarrenderer.scheduler import SolarScheduler
from lightx2v.models.video_encoders.hf.minimax_h3 import MiniMaxH3VideoVAE
from lightx2v.utils.profiler import ProfilingContext4DebugL1
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v.utils.request_defaults import get_input_value

# Released SolarRenderer tools/omni_preencode.py represents a still as a video.
SOLAR_STILL_REFERENCE_FRAMES = 13


def main_rank():
    return not dist.is_initialized() or dist.get_rank() == 0


def fit_frames(frames, height, width):
    source_height, source_width = frames.shape[1:3]
    if (source_height, source_width) == (height, width):
        return np.ascontiguousarray(frames)
    if source_width / source_height > width / height:
        crop_width = round(source_height * width / height)
        offset = (source_width - crop_width) // 2
        frames = frames[:, :, offset : offset + crop_width]
    else:
        crop_height = round(source_width * height / width)
        offset = (source_height - crop_height) // 2
        frames = frames[:, offset : offset + crop_height]
    with ThreadPoolExecutor(max_workers=16) as pool:
        return np.stack(list(pool.map(lambda frame: np.asarray(Image.fromarray(frame).resize((width, height), Image.Resampling.LANCZOS)), frames)))


def broadcast_tensor(value):
    if not dist.is_initialized():
        return value
    metadata = [(tuple(value.shape), value.dtype) if main_rank() else None]
    dist.broadcast_object_list(metadata, src=0)
    if not main_rank():
        value = torch.empty(metadata[0][0], dtype=metadata[0][1], device="cuda")
    dist.broadcast(value, src=0)
    return value


@RUNNER_REGISTER("solarrenderer")
class SolarRendererRunner(DefaultRunner):
    _WARMUP_SHAPES = ()  # The configured production canvas and frame count.
    _WARMUP_PROMPTS = ("A neon sports car drives along a synthwave highway at dusk. The semantic structure video determines the road, traffic and camera motion.",)

    def __init__(self, config):
        self.model = self.text_encoder = self.video_vae = None
        self.metrics = {}
        self.last_metrics = {}
        self.warmup_seconds = 0.0
        self.structure_frames = None
        super().__init__(config)

    def init_scheduler(self):
        self.scheduler = SolarScheduler(self.config)

    def load_model(self):
        if main_rank():
            logger.info("Loading native SolarRenderer {} transformer (attention={})", self.config["model_variant"], self.config["attn_type"])
        self.model = SolarModel(self.config["model_path"], self.config, self.init_device)
        self.vae_encode_streaming = self.config.get("vae_encode_streaming", False)
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        decode_parallel = bool(self.config.get("vae_decode_parallel", False) and world_size > 1)
        self.vae_encode_parallel = bool(self.config.get("vae_encode_parallel", False) and world_size > 1)
        if main_rank():
            self.text_encoder = MiniMaxH3Qwen3VLTextEncoder(self.config)
        if main_rank() or decode_parallel or self.vae_encode_parallel:
            self.video_vae = MiniMaxH3VideoVAE.from_pretrained(
                self.config["model_path"],
                device="cuda",
                cpu_offload=self.config.get("vae_cpu_offload", True),
                sensitive_layer_dtype=torch.float32,
                use_compile=self.config.get("vae_use_compile", False),
                attn_type=self.config.get("vae_attn_type", "torch_sdpa"),
                encoder_conv_mode=self.config.get("vae_encoder_conv_mode", "torch"),
                offload_granularity=self.config.get("video_vae_offload_granularity", "model"),
            )
        if decode_parallel:
            self.video_vae.enable_decode_parallel(group=self.model.seq_p_group)
            if main_rank():
                logger.info("Solar VAE tile decode parallel enabled over {} ranks", dist.get_world_size())
        elif self.config.get("vae_decode_parallel", False) and main_rank():
            logger.info("Solar VAE tile decode parallel disabled for single-rank inference")
        if self.vae_encode_parallel:
            self.video_vae.enable_encode_parallel()
            if main_rank():
                logger.info("Solar VAE tile encode parallel enabled over {} ranks", world_size)
        elif self.config.get("vae_encode_parallel", False) and main_rank():
            logger.info("Solar VAE tile encode parallel disabled for single-rank inference")

    def create_input_info(self, data):
        info = super().create_input_info(data)
        if not info.size or len(info.size) != 2 or any(isinstance(n, bool) or not isinstance(n, int) or n < 32 or n % 32 for n in info.size):
            raise ValueError("SolarRenderer size must be [height,width] with positive multiples of 32")
        if info.num_frames is None or isinstance(info.num_frames, bool) or info.num_frames < 22:
            raise ValueError("SolarRenderer num_frames must be >=22 and have the form 17*n+5")
        video_latent_num_frames(info.num_frames)
        if info.save_result_path and Path(info.save_result_path).suffix.lower() != ".mp4":
            raise ValueError("SolarRenderer save_result_path must end in .mp4")
        return info

    @contextmanager
    def measured(self, stage):
        torch.cuda.synchronize()
        start = time.perf_counter()
        yield
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        self.metrics[stage] = self.metrics.get(stage, 0.0) + seconds
        if main_rank() and not stage.startswith("chunk_"):
            logger.info("Solar {} cost: {:.6f} s", stage, seconds)

    def _references(self, dummy=False):
        height, width = self.input_info.size
        count = self.input_info.num_frames
        if dummy:
            frames = np.zeros((count, height, width, 3), dtype=np.uint8)
        else:
            if not self.input_info.video_path:
                raise ValueError("SolarRenderer v2v requires video_path")
            frames, fps, _ = decode_reference_video(self.input_info.video_path)
            frames = resample_reference_frames(frames, fps)
            if len(frames) < count:
                raise ValueError(f"Structure video holds {len(frames)} frames at 24 FPS, but {count} were requested")
            frames = fit_frames(frames[:count], height, width)
        refs = [MiniMaxH3PreparedReference(kind="video", frames=frames)]
        if self.input_info.image_path or dummy:
            image = Image.new("RGB", (width, height)) if dummy else Image.open(self.input_info.image_path).convert("RGB")
            first = fit_frames(np.asarray(image)[None], height, width)
            refs.append(MiniMaxH3PreparedReference(kind="video", frames=np.repeat(first, SOLAR_STILL_REFERENCE_FRAMES, axis=0)))
        return refs

    def _encode_observations(self, references, structure_shape):
        """Encode Solar's ordered [structure video, optional first-frame reference]."""

        def prepare_pixels(index):
            frames = references[index].frames
            if index:
                # H3 pads this still to the same video clip before posterior sampling.
                frames = frames[:1]
            # Transfer and broadcast compact FHWC pixels before GPU normalization.
            return torch.from_numpy(frames).cuda()

        count = [len(references) if main_rank() else 0]
        if self.vae_encode_parallel:
            dist.broadcast_object_list(count, src=0)
        observations = []
        with self.measured("vae_encoder"):
            for index in range(count[0]):
                if index == 0 and self.vae_encode_streaming:
                    observations.append(torch.zeros(structure_shape, dtype=torch.bfloat16, device="cuda"))
                    continue
                pixels = broadcast_tensor(self._on_main(lambda: prepare_pixels(index))) if self.vae_encode_parallel else prepare_pixels(index)
                pixels = pixels.float().div_(255).permute(3, 0, 1, 2)[None]
                latent = self.video_vae.encode_condition(pixels, video=True, return_cpu=False)
                if index:
                    latent = latent[:, :, :1]
                observations.append(latent.bfloat16().contiguous())
        return observations

    def run_input_encoder(self, *, dummy=False):
        references = self._on_main(lambda: self._references(dummy))
        if self.vae_encode_streaming and main_rank():
            self.structure_frames = references[0].frames
        expected = (1, 24, video_latent_num_frames(self.input_info.num_frames), self.input_info.size[0] // 16, self.input_info.size[1] // 16)

        def encode_text():
            with self.measured("text_encoder"):
                return self.text_encoder.infer(self.input_info.prompt, references=references)

        encoded = self._on_main(encode_text)
        observations = self._encode_observations(references, expected) if self.vae_encode_parallel else self._on_main(lambda: self._encode_observations(references, expected))
        if dist.is_initialized():
            encoded = {key: broadcast_tensor(encoded[key] if main_rank() else None) for key in ("prompt_embeds", "text_token_tags")}
            if not self.vae_encode_parallel:
                count = [len(observations) if main_rank() else 0]
                dist.broadcast_object_list(count, src=0)
                observations = [broadcast_tensor(observations[i] if main_rank() else None) for i in range(count[0])]
        if tuple(observations[0].shape) != expected:
            raise ValueError(f"Structure encoder produced {tuple(observations[0].shape)}, expected {expected}")
        return {"text_encoder_output": encoded, "observations": observations}

    def _encode_structure_chunk(self, chunk, posterior_noise):
        frame_start = chunk * FRAMES_PER_CHUNK
        latent_start = chunk * LATENTS_PER_CHUNK
        latent_end = min(latent_start + LATENTS_PER_CHUNK, self.scheduler.frames)

        def prepare_pixels():
            frames = self.structure_frames[frame_start : frame_start + FRAMES_PER_CHUNK]
            return torch.from_numpy(frames).cuda()

        def encode():
            pixels = broadcast_tensor(self._on_main(prepare_pixels)) if self.vae_encode_parallel else prepare_pixels()
            pixels = pixels.float().div_(255).permute(3, 0, 1, 2)[None].contiguous()
            padding = FRAMES_PER_CHUNK - pixels.shape[2]
            if padding:
                pixels = torch.cat((pixels, pixels[:, :, -1:].expand(-1, -1, padding, -1, -1)), dim=2)
            noise = posterior_noise[:, :, latent_start:latent_end] if main_rank() else None
            # Encode one complete clip without the whole-video trailing token drop.
            return self.video_vae.encode_condition(pixels, video=False, return_cpu=False, posterior_noise=noise).bfloat16().contiguous()

        with self.measured("vae_encoder"):
            latent = encode() if self.vae_encode_parallel else self._on_main(encode)
            if not self.vae_encode_parallel:
                latent = broadcast_tensor(latent)
        self.inputs["observations"][0][:, :, latent_start:latent_end].copy_(latent)
        self.scheduler.append_structure_chunk(latent)

    def _activate_transformer(self):
        if self.model.block_offload:
            self.model.pre_weight.to_cuda()
            self.model.post_weight.to_cuda()
        elif self.config.get("cpu_offload", False):
            self.model.to_cuda()

    def _offload_transformer(self):
        if not self.config.get("cpu_offload", False) or self.model is None:
            return
        torch.cuda.synchronize()
        if self.model.block_offload:
            self.model.pre_weight.to_cpu()
            self.model.post_weight.to_cpu()
            # A cancelled/failed forward may have stopped between buffer swaps.
            # The next request must reload block zero instead of trusting it.
            self.model.transformer_infer.offload_manager.need_init_first_buffer = True
        else:
            self.model.to_cpu()

    def denoise(self, *, warmup=False):
        height, width = self.input_info.size
        self.scheduler.prepare(self.input_info.seed, self.input_info.num_frames, height, width, self.inputs["text_encoder_output"]["text_token_tags"], self.inputs["observations"])
        posterior_noise = self.video_vae.sample_condition_noise(self.scheduler.shape, self.video_vae.sensitive_layer_dtype) if self.vae_encode_streaming and main_rank() else None
        self._activate_transformer()
        began = time.perf_counter()
        encode_seconds_before = self.metrics.get("vae_encoder", 0.0)
        chunk_times = []
        try:
            chunks = math.ceil(self.scheduler.frames / LATENTS_PER_CHUNK)
            steps = self.scheduler.infer_steps
            for chunk in range(chunks):
                self.check_stop()
                if self.vae_encode_streaming:
                    self._encode_structure_chunk(chunk, posterior_noise)
                start = time.perf_counter()
                self.scheduler.prepare_chunk(chunk)
                for step in range(steps):
                    self.check_stop()
                    with self.measured(f"chunk_{chunk}_step_{step}"):
                        self.scheduler.step_pre(step, warmup=warmup)
                        self.model.infer(self.inputs)
                        self.scheduler.step_post()
                    if self.progress_callback and not warmup:
                        self.progress_callback(100 * (chunk * steps + step + 1) / (chunks * steps), 100)
                self.scheduler.finish_chunk()
                # Only a subsequent chunk consumes this chunk's clean K/V.
                if chunk + 1 < chunks:
                    with self.measured(f"chunk_{chunk}_commit"):
                        self.scheduler.prepare_commit()
                        self.model.infer(self.inputs)
                torch.cuda.synchronize()
                chunk_times.append(time.perf_counter() - start)
                if main_rank():
                    logger.info("Solar chunk {}/{} completed in {:.3f} s", chunk + 1, chunks, chunk_times[-1])
            self.metrics["chunks_seconds"] = chunk_times
            self.metrics["dit_seconds"] = time.perf_counter() - began - (self.metrics.get("vae_encoder", 0.0) - encode_seconds_before)
            return self.scheduler.latents
        finally:
            self._offload_transformer()

    def decode(self, latents):
        def decode_local():
            with self.measured("vae_decoder"):
                return self.video_vae.decode(latents, return_cpu=True)

        if self.video_vae is not None and self.video_vae.decode_parallel:
            return decode_local()
        return self._on_main(decode_local)

    @staticmethod
    def _on_main(operation):
        result = error = None
        if main_rank():
            try:
                result = operation()
            except Exception as exc:
                error = exc
        if dist.is_initialized():
            status = [str(error) if error is not None else None]
            dist.broadcast_object_list(status, src=0)
            if status[0] is not None and error is None:
                raise RuntimeError(f"Solar rank-0 operation failed: {status[0]}")
        if error is not None:
            raise error
        return result

    def save_video(self, video):
        if not main_rank():
            return {"video": None}
        if self.input_info.return_result_tensor:
            return {"video": video.permute(0, 2, 1, 3, 4).contiguous().cpu()}
        path = self.input_info.save_result_path
        if path:
            import imageio.v2 as imageio

            Path(path).parent.mkdir(parents=True, exist_ok=True)
            frames = video[0].permute(1, 2, 3, 0)
            with imageio.get_writer(path, fps=24, codec="libx264", quality=8, macro_block_size=None) as writer:
                for frame_batch in frames.split(8):
                    pixels = frame_batch.float().clamp(0, 1).mul_(255).round_()
                    rgb = pixels.to(torch.uint8, memory_format=torch.contiguous_format).numpy()
                    for frame in rgb:
                        writer.append_data(frame)
            self.record_output("video", path)
            logger.info("SolarRenderer saved {} frames to {}", len(frames), path)
        return {"video": None}

    @ProfilingContext4DebugL1("RUN pipeline")
    def run_pipeline(self, input_info):
        self.input_info = input_info
        self.metrics = {}
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        try:
            self.inputs = self.run_input_encoder()
            latents = self.denoise()
            video = self.decode(latents)
            with self.measured("save_video"):
                result = self._on_main(lambda: self.save_video(video))
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated()
            if dist.is_initialized():
                measurements = torch.tensor([elapsed, peak], device="cuda", dtype=torch.float64)
                dist.all_reduce(measurements, op=dist.ReduceOp.MAX)
                elapsed, peak = measurements.tolist()
            self.metrics.update(
                pipeline_seconds=elapsed,
                peak_device_bytes=int(peak),
                warmup_seconds=self.warmup_seconds,
                variant=self.config["model_variant"],
                attn_type=self.config["attn_type"],
                frames=input_info.num_frames,
                size=input_info.size,
                world_size=dist.get_world_size() if dist.is_initialized() else 1,
            )
            self.last_metrics = dict(self.metrics)
            if main_rank():
                logger.info("Solar complete: {:.3f} s, {:.3f} generated FPS, peak {:.2f} GiB", elapsed, input_info.num_frames / elapsed, peak / 2**30)
            return result
        finally:
            self.end_run()

    def run_warmup(self):
        request = {"task": "v2v", "seed": 0, "save_result_path": None}
        for field in ("video_path", "image_path", "prompt", "size", "num_frames"):
            value = get_input_value(self.config, field)
            if value is not None:
                request[field] = value
        if not request.get("prompt"):
            request["prompt"] = self._WARMUP_PROMPTS[0]
        start = time.perf_counter()
        if main_rank():
            logger.info("Solar startup warmup begins (one full configured request, including clean commits)")
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            try:
                self.input_info = self.create_input_info(request)
                self.inputs = self.run_input_encoder(dummy=not bool(request.get("video_path")))
                latents = self.denoise(warmup=True)
                self.decode(latents)
                torch.cuda.synchronize()
            finally:
                self.end_run()
        self.warmup_seconds = time.perf_counter() - start
        if main_rank():
            logger.info("Solar Warmup cost: {:.3f} s", self.warmup_seconds)

    def end_run(self):
        self._offload_transformer()
        self.scheduler.clear()
        self.structure_frames = None
        if hasattr(self, "inputs"):
            del self.inputs
        self.input_info = None

    def close(self):
        with suppress(Exception):
            self.end_run()
        super().close()
        if self.model is not None:
            self.model.transformer_infer.compiled_blocks.clear()
        self.scheduler.transformer_infer = None
        if self.text_encoder is not None:
            self.text_encoder.unload()
        if self.video_vae is not None:
            self.video_vae.close_shared_cpu_weights()
        self.model = self.text_encoder = self.video_vae = None
        gc.collect()
        torch.cuda.empty_cache()
