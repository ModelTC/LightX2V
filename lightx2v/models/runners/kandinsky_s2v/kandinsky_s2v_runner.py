import os
from io import BytesIO

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image, ImageOps
from loguru import logger

from lightx2v.models.input_encoders.hf.kandinsky_s2v.encoder import AUDIO_SAMPLE_RATE, DEFAULT_NEGATIVE_PROMPT, DEFAULT_PROMPT, KandinskyS2VEncoder
from lightx2v.models.networks.kandinsky_s2v.model import KandinskyS2VModel
from lightx2v.models.runners.default_runner import DefaultRunner
from lightx2v.models.runners.kandinsky_s2v.config import RESOLUTIONS
from lightx2v.models.schedulers.kandinsky_s2v.scheduler import KandinskyS2VEulerScheduler, KandinskyS2VScheduler
from lightx2v.models.video_encoders.hf.kandinsky_s2v.vae import KandinskyS2VVAE
from lightx2v.server.metrics import monitor_cli
from lightx2v.utils.envs import GET_DTYPE, GET_RECORDER_MODE, GET_SENSITIVE_DTYPE
from lightx2v.utils.profiler import ProfilingContext4DebugL1, ProfilingContext4DebugL2
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v.utils.streaming_video import StreamingVideoWriter, video_chunk_to_uint8
from lightx2v.utils.video_io import normalize_vae_frames_
from lightx2v_platform.base.global_var import AI_DEVICE

TEMPORAL_COMPRESSION = 4
SPATIAL_COMPRESSION = 8


def select_resolution(image):
    aspect = image.width / image.height
    return min(RESOLUTIONS, key=lambda size: abs(aspect - size[1] / size[0]))


@RUNNER_REGISTER("kandinsky_s2v")
class KandinskyS2VRunner(DefaultRunner):
    """Speech-to-video in chunks of 32 latent frames (5 s), each conditioned on FramePack memory of the previous one.

    Under sequence parallelism rank 0 encodes the prompt, the speech and the reference frame, broadcasts them with
    its generator state, and decodes; every rank denoises its shard of the sequence.
    """

    # One warmup chunk per resolution bucket, with prompts of different lengths so the text length compiles as a
    # dynamic shape.
    _WARMUP_PROMPTS = (DEFAULT_PROMPT, "A person speaking.", "A woman talks to the camera in a bright room.")

    def init_scheduler(self):
        scheduler = KandinskyS2VScheduler if self.config["distilled"] else KandinskyS2VEulerScheduler
        self.scheduler = scheduler(self.config)

    @ProfilingContext4DebugL2("Load models")
    def load_model(self):
        if AI_DEVICE != "cuda" or GET_DTYPE() != torch.bfloat16 or GET_SENSITIVE_DTYPE() != torch.float32:
            raise ValueError("Kandinsky S2V requires a CUDA device with DTYPE=BF16 and SENSITIVE_LAYER_DTYPE=FP32")
        config = self.config
        world_size = dist.get_world_size() if dist.is_initialized() else int(os.environ.get("WORLD_SIZE", "1"))
        if world_size != (config.get("parallel") or {}).get("seq_p_size", 1):
            raise ValueError("Launch one process per device configured for Kandinsky S2V sequence parallelism")
        self.model = KandinskyS2VModel(config["model_path"], config, self.init_device)
        self.group = self.model.seq_p_group
        self.rank = 0 if self.group is None else dist.get_rank(self.group)
        if self.rank == 0:
            self._parked_blocks = []
            device, offload = torch.device(AI_DEVICE), config.get("cpu_offload", False)
            self.encoder = KandinskyS2VEncoder(config["model_path"], device, cpu_offload=config.get("text_encoder_cpu_offload", offload))
            self.vae = KandinskyS2VVAE(config["model_path"], device, cpu_offload=config.get("vae_cpu_offload", offload))

    def create_input_info(self, request_data):
        info = super().create_input_info(request_data)
        if not info.prompt.strip():
            # An empty prompt leaves the text cross-attention nothing to attend to.
            info.prompt = DEFAULT_PROMPT
        if info.negative_prompt and info.negative_prompt.strip() and self.config["guidance_scale"] == 1.0:
            raise ValueError("negative_prompt requires guidance on a base checkpoint")
        if not info.image_path or not info.audio_path:
            raise ValueError("Kandinsky S2V requires image_path and audio_path")
        if info.size and tuple(info.size) not in RESOLUTIONS:
            raise ValueError(f"size must be one of {[list(size) for size in RESOLUTIONS]} as [height, width], or empty")
        if info.num_chunks is not None and (type(info.num_chunks) is not int or info.num_chunks < 1):
            raise ValueError("num_chunks must be a positive integer")
        return info

    def chunk_frames(self):
        return (self.config["num_latent_frames"] - 1) * TEMPORAL_COMPRESSION + 1

    def _encode_inputs(self, generator):
        """Rank 0: conditions of the whole request and the reference latent, which draws from ``generator``."""
        import librosa

        # A previous request may have failed partway through the transfer back to CUDA.
        # Retry here, inside the rank-0 error broadcast, before any rank enters the DiT.
        self._restore_decode_blocks()
        info = self.input_info
        waveform = librosa.load(info.audio_path, sr=AUDIO_SAMPLE_RATE, mono=True)[0]
        fps = int(self.config["fps"])
        # Converting samples to float seconds first can drop a frame at exact frame boundaries.
        track_frames = waveform.shape[0] * fps // AUDIO_SAMPLE_RATE
        if not track_frames:
            raise ValueError(f"The speech track must cover at least one frame at {fps} fps")
        chunk_seconds = self.chunk_frames() / fps
        num_chunks = self.encoder.plan_chunks(waveform.shape[0], chunk_seconds, info.num_chunks)
        negative = None
        if self.config["guidance_scale"] != 1.0:
            negative = info.negative_prompt if info.negative_prompt and info.negative_prompt.strip() else DEFAULT_NEGATIVE_PROMPT
        tensors = self.encoder.infer(info.prompt, waveform, num_chunks * chunk_seconds, negative)
        with Image.open(info.image_path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
        height, width = info.size or select_resolution(image)
        tensors["reference"] = self.vae.encode_image(image, height, width, generator)
        meta = {
            "num_chunks": num_chunks,
            "track_frames": track_frames,
            "size": (height, width),
            "generator_state": generator.get_state(),
        }
        return tensors, meta, waveform

    def _broadcast_inputs(self, generator):
        if self.group is None:
            return self._encode_inputs(generator)
        payload = [None]
        waveform = None
        if self.rank == 0:
            try:
                tensors, meta, waveform = self._encode_inputs(generator)
                payload[0] = (meta, {key: (tensor.shape, tensor.dtype) for key, tensor in tensors.items()})
            except Exception as exc:
                dist.broadcast_object_list([{"error": str(exc)}], src=0, group=self.group)
                raise
        dist.broadcast_object_list(payload, src=0, group=self.group)
        if isinstance(payload[0], dict) and "error" in payload[0]:
            raise RuntimeError(f"Kandinsky S2V rank 0 failed to encode the inputs: {payload[0]['error']}")
        meta, shapes = payload[0]
        if self.rank != 0:
            tensors = {key: torch.empty(shape, dtype=dtype, device=AI_DEVICE) for key, (shape, dtype) in shapes.items()}
            generator.set_state(meta["generator_state"])
        for tensor in tensors.values():
            dist.broadcast(tensor.contiguous(), src=0, group=self.group)
        return tensors, meta, waveform

    def _memory_buckets(self):
        """``(frames, height multiple, width multiple)`` of each FramePack memory bucket in ``[1x, 2x, 4x]`` order."""
        config = self.config
        patch = config["patch_size"]
        coefs = (config["patch_proj1x_coef"], config["patch_proj2x_coef"], config["patch_proj4x_coef"])
        return [(frames, patch[1] * coef[1], patch[2] * coef[2]) for frames, coef in zip(config["frame_buckets"], coefs)]

    def _init_memory(self, height, width):
        """Empty FramePack memory, FP32 like the latents."""
        channels = self.config["in_visual_dim"]
        return [torch.zeros(frames, height // h * h, width // w * w, channels, device=AI_DEVICE) for frames, h, w in self._memory_buckets()]

    def _roll_memory(self, latents):
        """The tail of a chunk becomes the next chunk's memory, the most recent frames at full resolution."""
        end = latents.shape[0]
        memory = []
        for frames, h, w in self._memory_buckets():
            window = latents[end - frames : end]
            memory.append(window[:, : latents.shape[1] // h * h, : latents.shape[2] // w * w].clone())
            end -= frames
        return memory

    def _on_rank0(self, fn, *args):
        """Run rank-0-only work and raise its failure on every rank, so no rank is left waiting in a collective."""
        if self.group is None:
            fn(*args)
            return
        failed = torch.zeros(1, dtype=torch.int32, device=AI_DEVICE)
        if self.rank == 0:
            try:
                fn(*args)
            except Exception:
                failed.fill_(1)
                raise
            finally:
                dist.broadcast(failed, src=0, group=self.group)
        else:
            dist.broadcast(failed, src=0, group=self.group)
            if failed.item():
                raise RuntimeError("Kandinsky S2V rank 0 failed, see its log")

    def _start_writer(self, waveform, total_frames, height, width):
        self.video_writer = StreamingVideoWriter(self.input_info.save_result_path, self.config["fps"])
        self.video_writer.set_audio(torch.from_numpy(waveform), AUDIO_SAMPLE_RATE, num_frames=total_frames)
        self.video_writer.start(height, width)

    def _restore_decode_blocks(self):
        if not self._parked_blocks:
            return
        torch.cuda.empty_cache()
        while self._parked_blocks:
            # Keep partially restored blocks on the stack until all their tensors are back.
            self._parked_blocks[-1].to_cuda()
            self._parked_blocks.pop()

    def _decode_chunk(self, latents):
        """Temporarily move idle DiT blocks off rank 0 when VAE decoding needs the space."""
        if self.model.cpu_offload or not self.config.get("dit_offload_during_decode", False):
            return self.vae.decode(latents)

        height, width = latents.shape[1:3]
        # HunyuanVideo decoding reserves about 39 GiB at 512x768 on H100. Allow
        # extra space for fragmentation and scale with the output pixel count.
        pixels = height * width * SPATIAL_COMPRESSION**2
        workspace = (48 << 30) * pixels // (512 * 768)
        free, _ = torch.cuda.mem_get_info()
        allocation_limit = free + torch.cuda.memory_reserved() - workspace
        try:
            for block in reversed(self.model.transformer_weights.blocks):
                if torch.cuda.memory_allocated() <= allocation_limit:
                    break
                self._parked_blocks.append(block)
                block.to_cpu()
            if self._parked_blocks:
                torch.cuda.empty_cache()
            return self.vae.decode(latents)
        finally:
            self._restore_decode_blocks()

    def _emit(self, latents, frames_left, result_chunks):
        """Rank 0: decode a chunk and hand at most ``frames_left`` frames to the writer or the result."""
        info = self.input_info
        if not (info.save_result_path or info.return_result_tensor):
            return
        pixels = self._decode_chunk(latents)[:, :, :frames_left]
        if info.return_result_tensor:
            result_chunks.append(normalize_vae_frames_(pixels).cpu())
        else:
            self.video_writer.submit(video_chunk_to_uint8(pixels, device=pixels.device))
            # Finalization can fail too. Keep it inside the rank-0 error broadcast.
            if frames_left <= self.chunk_frames():
                self.video_writer.close()
                logger.info(f"Saved Kandinsky S2V result to {info.save_result_path}")

    def _generate(self, run_segment):
        info = self.input_info
        config = self.config
        self.video_writer = None
        self.check_stop()
        generator = torch.Generator(AI_DEVICE).manual_seed(info.seed)
        tensors, meta, waveform = self._broadcast_inputs(generator)
        audio_chunks = meta["num_chunks"]
        height, width = meta["size"]
        chunk_frames = self.chunk_frames()
        total_frames = min(audio_chunks * chunk_frames, meta["track_frames"])
        # A partial frame can require another audio chunk but produces no video.
        num_chunks = (total_frames + chunk_frames - 1) // chunk_frames
        if info.save_result_path and not info.return_result_tensor:
            self._on_rank0(self._start_writer, waveform, total_frames, height, width)

        dtype = GET_DTYPE()
        audio = tensors["audio_embeds"]
        tokens_per_chunk = audio.shape[0] // audio_chunks
        latent_shape = (config["num_latent_frames"], height // SPATIAL_COMPRESSION, width // SPATIAL_COMPRESSION, config["in_visual_dim"])
        memory = self._init_memory(*latent_shape[1:3])
        self.video_segment_num = num_chunks
        result_chunks = []
        frames_left = total_frames
        for index in range(num_chunks):
            self.check_stop()
            noise = torch.randn(latent_shape, generator=generator, device=AI_DEVICE, dtype=torch.float32)
            self.scheduler.prepare(noise)
            self.inputs = {
                "prompt_embeds": tensors["prompt_embeds"].to(dtype),
                "pooled_prompt_embeds": tensors["pooled_prompt_embeds"].to(dtype),
                "audio": audio[index * tokens_per_chunk : (index + 1) * tokens_per_chunk].to(dtype),
                "reference": tensors["reference"].to(dtype),
                "memory": [buffer.to(dtype) for buffer in memory],
            }
            if config["guidance_scale"] != 1.0:
                self.inputs["negative_prompt_embeds"] = tensors["negative_prompt_embeds"].to(dtype)
                self.inputs["negative_pooled_prompt_embeds"] = tensors["negative_pooled_prompt_embeds"].to(dtype)
            latents = run_segment(index)
            if index + 1 < num_chunks:
                memory = self._roll_memory(latents)
            self._on_rank0(self._emit, latents, frames_left, result_chunks)
            frames_left -= chunk_frames
        return torch.cat(result_chunks) if result_chunks else None

    @torch.no_grad()
    @ProfilingContext4DebugL1(
        "RUN pipeline",
        recorder_mode=GET_RECORDER_MODE(),
        metrics_func=monitor_cli.lightx2v_worker_request_duration,
        metrics_labels=["KandinskyS2VRunner"],
    )
    def run_pipeline(self, input_info):
        if GET_RECORDER_MODE():
            monitor_cli.lightx2v_worker_request_count.inc()
        self.input_info = input_info
        try:
            video = self._generate(self.run_segment)
        except BaseException:
            if self.video_writer:
                self.video_writer.abort()
            raise
        finally:
            self.video_writer = None
            self.end_run()
        if GET_RECORDER_MODE():
            monitor_cli.lightx2v_worker_request_success.inc()
        return {"video": video}

    @ProfilingContext4DebugL1("Warmup")
    @torch.no_grad()
    def run_warmup(self):
        """Run every resolution bucket once: one step of one chunk, decoded to a discarded tensor."""
        import soundfile as sf

        silence = BytesIO()
        sf.write(silence, np.zeros(AUDIO_SAMPLE_RATE, dtype=np.float32), AUDIO_SAMPLE_RATE, format="WAV")
        cudnn = torch.backends.cudnn
        benchmark, deterministic = cudnn.benchmark, cudnn.deterministic
        for (height, width), prompt in zip(RESOLUTIONS, self._WARMUP_PROMPTS):
            image = BytesIO()
            Image.new("RGB", (width, height)).save(image, format="PNG")
            image.seek(0)
            silence.seek(0)
            try:
                # Match the cuDNN kernels selected by seed_all() in run_request.
                cudnn.benchmark, cudnn.deterministic = False, True
                self.input_info = self.get_input_info_type("s2v")(task="s2v", prompt=prompt, seed=0, size=[height, width], image_path=image, audio_path=silence)
                self.input_info.return_result_tensor = True
                logger.info(f"Warmup Kandinsky S2V: size={height}x{width}")
                self._generate(self._warmup_segment)
            finally:
                cudnn.benchmark, cudnn.deterministic = benchmark, deterministic
                self.scheduler.clear()
                self.input_info = None
                self.__dict__.pop("inputs", None)
        self._maybe_freeze_gc()

    def _warmup_segment(self, _index):
        self.scheduler.step_pre(0)
        self.model.infer(self.inputs)
        self.scheduler.step_post()
        return self.scheduler.latents
