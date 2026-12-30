"""Audio-driven cropped-video editing on the native Wan2.2 dense lifecycle."""

import os
import time
from contextlib import contextmanager
from pathlib import Path

import imageio_ffmpeg as ffmpeg
import numpy as np
import torch
from loguru import logger
from safetensors import safe_open

from lightx2v.common.request import get_input_value
from lightx2v.models.input_encoders.hf.hubert.model import HubertAudioEncoder, load_audio
from lightx2v.models.input_encoders.hf.tbdub.video import continuation_frames, match_reference_colors, match_reference_colors_gpu, read_video, video_tensor
from lightx2v.models.networks.wan.tbdub_model import TBDubModel
from lightx2v.models.runners.base_runner import BaseRunner
from lightx2v.models.runners.wan.wan_runner import Wan22DenseRunner
from lightx2v.models.schedulers.wan.tbdub.scheduler import TBDubScheduler
from lightx2v.models.video_encoders.hf.wan.tbdub_vae import TBDubVAE
from lightx2v.utils.envs import GET_DTYPE, GET_SENSITIVE_DTYPE
from lightx2v.utils.parallel import is_main_process
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v.utils.video_io import direct_video_output, write_rgb_video
from lightx2v_platform.base.global_var import AI_DEVICE


@RUNNER_REGISTER("tbdub")
class TBDubRunner(Wan22DenseRunner):
    supported_lora_modes = ("merge",)

    # These are checkpoint temporal conventions, not the requested output length.
    clip_frames = 77
    motion_frames = 5
    motion_latent_frames = 2
    stride_frames = 72
    fps = 25

    def __init__(self, config):
        if config.get("color_correction", True) and not config.get("tbdub_gpu_color", False):
            try:
                import skimage.color  # noqa: F401
            except ImportError as error:
                raise ImportError("TBDub color correction requires scikit-image: pip install 'lightx2v[tbdub]' (or pip install scikit-image)") from error
        if config.get("model_variant", "student") != "student":
            raise ValueError("TBDub currently supports the standalone student checkpoint only")
        if config.get("fps", 25) != self.fps:
            raise ValueError("TBDub's audio/video conditioning requires fps=25")
        if GET_DTYPE() != torch.bfloat16 or GET_SENSITIVE_DTYPE() != torch.bfloat16:
            raise ValueError("TBDub student requires DTYPE=BF16 and SENSITIVE_LAYER_DTYPE=BF16 (or None)")
        for option in ("lazy_load", "unload_modules", "disagg_mode", "use_tae", "use_stream_vae", "use_tiling_vae"):
            if config.get(option):
                raise NotImplementedError(f"TBDub does not support {option}; use native resident/model/block offload")
        if config.get("lora_configs"):
            raise NotImplementedError("TBDub is a standalone student; additional LoRA loading has not been validated")
        self.adaptive_paste = config.get("tbdub_adaptive_paste", False)
        if self.adaptive_paste and (config.get("color_correction", True) or config.get("replace_border_latents", True)):
            raise ValueError("Adaptive paste requires color_correction=false and replace_border_latents=false")
        self.vram_lock = os.getenv("DUB_VRAM_LOCK")
        if self.vram_lock and config.get("parallel", False):
            raise ValueError("DUB_VRAM_LOCK requires a single GPU")
        super().__init__(config)
        self.vae_cls = TBDubVAE

    def init_scheduler(self):
        self.scheduler = TBDubScheduler(self.config)

    def load_transformer(self):
        return TBDubModel(self.config["model_path"], self.config, self.init_device)

    def load_text_encoder(self):
        path = Path(self.config["prompt_embedding_path"])
        if path.suffix == ".safetensors":
            with safe_open(path, framework="pt") as weights:
                self.prompt_embedding = weights.get_tensor("null_prompt_embedding")
        else:
            self.prompt_embedding = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(self.prompt_embedding, torch.Tensor) or self.prompt_embedding.shape not in ((512, 4096), (1, 512, 4096)):
            raise ValueError("TBDub requires a [512,4096] or [1,512,4096] null prompt tensor")
        return None

    def load_image_encoder(self):
        return None

    def load_vae_encoder(self):
        offload = self.config.get("vae_cpu_offload", self.config.get("cpu_offload", False))
        return self.vae_cls(continuous=self.adaptive_paste, **self._build_wan22_vae_config(offload))

    def load_model(self):
        super().load_model()
        self.audio_encoder = HubertAudioEncoder(
            self.config["audio_encoder_path"],
            device=AI_DEVICE,
            cpu_offload=self.config.get("audio_encoder_cpu_offload", self.config.get("cpu_offload", False)),
            num_frames=self.clip_frames,
            fp8=self.config.get("hubert_fp8", False),
        )

    def prepare_request(self, request_data):
        # Output duration follows driving audio, not Wan's 4n+1 request rule.
        inputs = BaseRunner.prepare_request(self, request_data)
        for name in ("video_path", "audio_path"):
            if not getattr(inputs, name) or not Path(getattr(inputs, name)).is_file():
                raise ValueError(f"TBDub v2v requires an existing local {name}")
        if Path(inputs.audio_path).suffix.lower() == ".npy":
            raise ValueError("audio_path must be a media file (for example WAV), not an unframed NumPy waveform")
        if inputs.num_frames is not None and inputs.num_frames < 1:
            raise ValueError("num_frames must be positive; omit it to follow the driving audio")
        if list(inputs.size or get_input_value(self.config, "size")) != [512, 512]:
            raise ValueError("The released TBDub student edits 512x512 face crops")
        if not inputs.return_result_tensor and not inputs.save_result_path:
            raise ValueError("TBDub requires save_result_path or return_result_tensor=true")
        return inputs

    def _encode_reference(self, frames):
        def chunks():
            yield video_tensor(frames[:1], AI_DEVICE, GET_DTYPE())
            for start in range(1, len(frames), 4):
                self.check_stop()
                yield video_tensor(frames[start : start + 4], AI_DEVICE, GET_DTYPE())

        return self.vae_encoder.encode_reference(chunks()).to(GET_DTYPE())

    def _save_paste_reference(self, path, reference, generated, frame_count):
        # Drop the five-frame motion prefix. Each remaining latent covers four output frames.
        delta = (reference.float() - generated.float())[:, self.motion_latent_frames :]
        energy = delta.square().mean(0, keepdim=True)
        energy = torch.nn.functional.max_pool2d(energy, 3, stride=1, padding=1)[0].square()
        weights = energy / (energy + self.scheduler.reference_scale**4)
        frames = self._decode_frames(reference, frame_count)
        np.savez(Path(path).with_suffix(".paste.npz"), reference=frames.cpu().numpy(), weights=weights.cpu().numpy())

    def _run_window(self, index, pixels, features, context, motion, *, ref_latents=None):
        if ref_latents is None:
            ref_latents = self.get_vae_encoder_output(pixels).to(GET_DTYPE())
        if motion is None:
            # The causal encoder emits the same two latents for the five-frame prefix.
            motion = ref_latents[:, : self.motion_latent_frames]
        offset = index * self.stride_frames - self.motion_frames
        self.inputs = {
            "ref_latents": ref_latents,
            "motion_latents": motion,
            "audio_feats": self.audio_encoder.crop_overlap_audio_window(features, offset).to(device=AI_DEVICE, dtype=GET_DTYPE()),
            "text_encoder_output": {"context": context},
        }
        self.scheduler.prepare_loop(ref_latents, self.input_info.seed + index, motion)
        return self.run_segment(index)

    @contextmanager
    def _vram_guard(self):
        if not self.vram_lock:
            yield
            return

        import fcntl

        with open(self.vram_lock, "a") as lock:
            deadline = time.monotonic() + 1800
            while time.monotonic() < deadline:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(0.1)
            else:
                raise TimeoutError(f"Timed out waiting for VRAM lock {lock.name}")
            try:
                yield
            finally:
                self.maybe_empty_cache(force=True)

    @torch.no_grad()
    def run_warmup(self):
        with self._vram_guard():
            self._warmup()
        self._maybe_freeze_gc()

    def _warmup(self):
        logger.info("Warming up TBDub at 512x512, one 77-frame conditioning window")
        self.input_info = self.create_input_info({"task": "v2v", "size": [512, 512], "seed": 42})
        self.video_segment_num = 1
        try:
            waveform = np.zeros(self.stride_frames * 16000 // self.fps, dtype=np.float32)
            features = self.audio_encoder.audio2feat(waveform, pad_end=True)
            pixels = torch.zeros((3, self.clip_frames, 512, 512), device=AI_DEVICE, dtype=GET_DTYPE())
            context = self.prompt_embedding.to(device=AI_DEVICE, dtype=GET_DTYPE())
            latents = self._run_window(0, pixels, features, context, motion=None)
            if is_main_process():
                if self.vram_lock:
                    self._decode_frames(latents, self.stride_frames)
                else:
                    self.vae_decoder.decode(latents)
            del pixels, features, context, latents
            if is_main_process() and self.config.get("color_correction", True) and self.config.get("tbdub_gpu_color", False):
                colors = torch.zeros((8, 512, 512, 3), device=AI_DEVICE, dtype=torch.uint8)
                # Inductor specializes singleton batches separately from larger batches.
                match_reference_colors_gpu(colors, colors.clone())
                match_reference_colors_gpu(colors[:1], colors[:1].clone())
        except BaseException as error:
            self._cleanup_failed_request(error)
            raise
        finally:
            self.end_run()

    @staticmethod
    def _pixels(decoded):
        return ((decoded.to(GET_DTYPE()).permute(1, 2, 3, 0) + 1) * 127.5).clamp(0, 255).byte()

    def _decode_frames(self, latents, frame_count):
        if not self.vram_lock and not (self.adaptive_paste and frame_count > 256):
            decoded = self.vae_decoder.decode(latents)[0, :, self.motion_frames : self.motion_frames + frame_count]
            return self._pixels(decoded)

        chunks = latents.split(12, dim=1)
        frames = []
        for i, chunk in enumerate(chunks):
            decoded = self.vae_decoder.cached_decode_withflag(chunk, i == 0, i == len(chunks) - 1)
            frames.append(self._pixels(decoded[0]).cpu())
            del decoded
        return torch.cat(frames)[self.motion_frames : self.motion_frames + frame_count]

    @torch.no_grad()
    def run_pipeline(self, input_info):
        with self._vram_guard():
            return self._render(input_info)

    def _render(self, input_info):
        self.input_info = input_info
        try:
            waveform = load_audio(input_info.audio_path)
            frame_count = len(waveform) * self.fps // 16000
            if input_info.num_frames is not None:
                frame_count = min(frame_count, input_info.num_frames)
            if frame_count < 1:
                raise ValueError("Driving audio must contain at least one video frame (40 ms)")
            self.video_segment_num = (frame_count + self.stride_frames - 1) // self.stride_frames
            required_frames = self.video_segment_num * self.stride_frames
            source = read_video(input_info.video_path, self.get_target_size(), self.fps, required_frames)
            reference, output_reference = continuation_frames(source, required_frames, self.motion_frames)
            features = self.audio_encoder.audio2feat(waveform, pad_end=True)
            context = self.prompt_embedding.to(device=AI_DEVICE, dtype=GET_DTYPE())
            encoded = self._encode_reference(reference) if self.adaptive_paste else None
            motion = None
            segments = []
            deliver_video = is_main_process() or input_info.return_result_tensor
            for index in range(self.video_segment_num):
                self.check_stop()
                logger.info("TBDub window {}/{}", index + 1, self.video_segment_num)
                start = index * self.stride_frames
                if encoded is None:
                    pixels = video_tensor(reference[start : start + self.clip_frames], AI_DEVICE, GET_DTYPE())
                    latents = self._run_window(index, pixels, features, context, motion)
                else:
                    offset = start // 4
                    window = encoded[:, offset : offset + 1 + (self.clip_frames - 1) // 4].contiguous()
                    latents = self._run_window(index, None, features, context, motion, ref_latents=window)
                motion = latents[:, -self.motion_latent_frames :].clone()
                if deliver_video:
                    segment = latents[:, self.motion_latent_frames if index else 0 :]
                    segments.append(segment.cpu() if self.video_segment_num > 1 else segment)
            if not deliver_video:
                return {"video": None, "audio": None}
            # Keep the VAE temporal cache across windows to avoid boundary flicker.
            joined = torch.cat(segments, dim=1).to(device=AI_DEVICE, dtype=GET_DTYPE()) if self.video_segment_num > 1 else segments[0]
            # The first latent decodes to one frame, and each subsequent latent
            # adds four. A short final window only needs its causal prefix.
            latent_count = 1 + (self.motion_frames + frame_count - 1 + 3) // 4
            if encoded is not None and is_main_process() and input_info.save_result_path:
                self._save_paste_reference(input_info.save_result_path, encoded[:, :latent_count], joined[:, :latent_count], frame_count)
            frames = self._decode_frames(joined[:, :latent_count], frame_count)
            if self.config.get("color_correction", True):
                if self.config.get("tbdub_gpu_color", False):
                    chunks = []
                    for start in range(0, frame_count, 8):
                        batch = frames[start : start + 8].contiguous().to(AI_DEVICE)
                        reference_batch = torch.from_numpy(output_reference[start : start + len(batch)]).to(AI_DEVICE)
                        chunks.append(match_reference_colors_gpu(batch, reference_batch).cpu())
                    frames = torch.cat(chunks)
                else:
                    frames = torch.from_numpy(match_reference_colors(frames.cpu().numpy(), output_reference[:frame_count]))
            if is_main_process() and input_info.save_result_path:
                with direct_video_output(input_info.save_result_path) as output:
                    write_rgb_video(frames.cpu().numpy(), output, self.fps, ffmpeg_exe=ffmpeg.get_ffmpeg_exe(), lossless=self.config.get("save_lossless", False), audio_path=input_info.audio_path)
            return {"video": frames.cpu().float().div_(255) if input_info.return_result_tensor else None, "audio": None}
        except BaseException as error:
            self._cleanup_failed_request(error)
            raise
        finally:
            self.end_run()

    def _cleanup_failed_request(self, error):
        # A successful Wan block loop prefetches block 0 into the next slot.
        # A failed loop can leave either slot at an arbitrary block. Drain all
        # transfers before moving weights, and force initialization on reuse.
        actions = []
        infer = getattr(self.model, "transformer_infer", None)
        manager = getattr(infer, "offload_manager", None)
        if manager is not None:
            manager.need_init_first_buffer = True
            actions.extend((f"synchronize {name}", getattr(manager, name).synchronize) for name in ("init_stream", "cuda_load_stream", "compute_stream"))
        if self.config.get("cpu_offload", False):
            if self.config.get("offload_granularity") == "model":
                actions.append(("offload DiT", self.model.to_cpu))
            else:
                actions.extend((("offload DiT pre-weights", self.model.pre_weight.to_cpu), ("offload DiT head", self.model.transformer_weights.non_block_weights_to_cpu)))
        vaes = [self.vae_encoder]
        if self.vae_decoder is not self.vae_encoder:
            vaes.append(self.vae_decoder)
        for vae in vaes:
            codec = getattr(vae, "model", None)
            if codec is not None:
                actions.append(("clear VAE temporal cache", codec.clear_cache))
            if vae.cpu_offload:
                actions.append(("offload VAE", vae.to_cpu))
        for description, cleanup in actions:
            try:
                cleanup()
            except BaseException as cleanup_error:
                # Preserve the generation error and still attempt the remaining
                # releases (a CUDA failure can also make synchronization fail).
                error.add_note(f"TBDub cleanup failed to {description}: {cleanup_error!r}")
