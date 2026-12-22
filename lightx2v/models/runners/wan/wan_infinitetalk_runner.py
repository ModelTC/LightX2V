import gc
import json
import math
import os
import random
import shutil
import subprocess
import tempfile
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from dataclasses import replace
from uuid import uuid4

import imageio_ffmpeg as ffmpeg
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from loguru import logger

from lightx2v.models.input_encoders.hf.infinitetalk.audio_encoder import InfiniteTalkAudioEncoder
from lightx2v.models.networks.wan.infinitetalk_model import WanInfiniteTalkModel
from lightx2v.models.runners.wan.input_info import WanAudioState
from lightx2v.models.runners.wan.wan_runner import WanRunner
from lightx2v.models.schedulers.wan.infinitetalk.scheduler import InfiniteTalkScheduler
from lightx2v.models.video_encoders.hf.wan.vae import WanVAE
from lightx2v.server.metrics import monitor_cli
from lightx2v.utils.audio_io import load_audio_file
from lightx2v.utils.envs import GET_DTYPE, GET_RECORDER_MODE
from lightx2v.utils.profiler import ProfilingContext4DebugL1, ProfilingContext4DebugL2
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v.utils.request_defaults import get_input_value
from lightx2v.utils.utils import get_rank_and_world_size, is_main_process, wan_vae_to_comfy
from lightx2v.utils.va_controller import VAController
from lightx2v.utils.video_io import atomic_video_output, resolve_video_output_path, write_muxed_mp4, write_rgb_video, x264_ffmpeg_args
from lightx2v_platform.base.global_var import AI_DEVICE

torch_device_module = getattr(torch, AI_DEVICE)

try:
    import librosa
except ImportError:
    librosa = None

try:
    import pyloudnorm as pyln
except ImportError:
    pyln = None

try:
    from decord import VideoReader, cpu
except ImportError:
    VideoReader = None
    cpu = None


VID_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm", ".mpeg", ".mpg")

ASPECT_RATIO_627 = {
    "0.26": ([320, 1216], 1),
    "0.38": ([384, 1024], 1),
    "0.50": ([448, 896], 1),
    "0.67": ([512, 768], 1),
    "0.82": ([576, 704], 1),
    "1.00": ([640, 640], 1),
    "1.22": ([704, 576], 1),
    "1.50": ([768, 512], 1),
    "1.86": ([832, 448], 1),
    "2.00": ([896, 448], 1),
    "2.50": ([960, 384], 1),
    "2.83": ([1088, 384], 1),
    "3.60": ([1152, 320], 1),
    "3.80": ([1216, 320], 1),
    "4.00": ([1280, 320], 1),
}

ASPECT_RATIO_960 = {
    "0.22": ([448, 2048], 1),
    "0.29": ([512, 1792], 1),
    "0.36": ([576, 1600], 1),
    "0.45": ([640, 1408], 1),
    "0.55": ([704, 1280], 1),
    "0.63": ([768, 1216], 1),
    "0.76": ([832, 1088], 1),
    "0.88": ([896, 1024], 1),
    "1.00": ([960, 960], 1),
    "1.14": ([1024, 896], 1),
    "1.31": ([1088, 832], 1),
    "1.50": ([1152, 768], 1),
    "1.58": ([1216, 768], 1),
    "1.82": ([1280, 704], 1),
    "1.91": ([1344, 704], 1),
    "2.20": ([1408, 640], 1),
    "2.30": ([1472, 640], 1),
    "2.67": ([1536, 576], 1),
    "2.89": ([1664, 576], 1),
    "3.62": ([1856, 512], 1),
    "3.75": ([1920, 512], 1),
}


def _is_video(path):
    return os.path.splitext(path)[1].lower() in VID_EXTENSIONS


@contextmanager
def _sync_segment_errors():
    """Propagate local decode and recording failures before the next collective or file publication."""
    _, world_size = get_rank_and_world_size()
    if world_size == 1:
        yield
        return

    errors = [None] * world_size
    error = None
    try:
        yield
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        dist.all_gather_object(errors, error)

    for rank, detail in enumerate(errors):
        if detail is not None:
            raise RuntimeError(f"InfiniteTalk failed on rank {rank}: {detail}")


@RUNNER_REGISTER("infinitetalk")
class InfiniteTalkRunner(WanRunner):
    input_info_state = WanAudioState
    supported_lora_modes = ("merge",)

    _WARMUP_SHAPES = ((480, 480), (544, 960))
    _WARMUP_PROMPTS = (
        "A speaker addresses the camera.",
        "The speaker talks in a relaxed manner, matching their mouth movements to the rhythm of the supplied audio. They occasionally blink, glance to one side, and make a small hand gesture before returning their attention to the camera, with the background remaining steady.",
    )
    _WARMUP_STEP_COUNT = 2

    def __init__(self, config):
        super().__init__(config)
        assert self.config["task"] == "s2v", "InfiniteTalk runner expects task=s2v"
        self.audio_sample_rate = int(self.config.get("audio_sample_rate", 16000))
        self.target_fps = int(self.config.get("fps", 25))
        self.adapter_mode = self.config.get("infinitetalk_mode", "single")
        self.video_audio_array = None
        self.cond_video_temp_path = None
        self.cond_video_duration = None
        self.va_controller = None
        self.stream_save_video = False
        self.cond_video_reader = None
        self.cond_video_reader_path = None
        self.cond_static_image = None
        self.cond_static_image_path = None
        self.cond_frame_cache = {}
        self.cond_video_fps = None
        self.cond_video_frame_count = None

    def init_scheduler(self):
        self.scheduler = InfiniteTalkScheduler(self.config)

    @ProfilingContext4DebugL1("Warmup")
    @torch.no_grad()
    def run_warmup(self):
        num_frames = int(get_input_value(self.config, "num_frames"))
        model_offload = self.config.get("cpu_offload", False) and self.config.get("offload_granularity", "block") == "model"
        numpy_rng, python_rng = np.random.get_state(), random.getstate()
        try:
            with torch.random.fork_rng(devices=[torch_device_module.current_device()], device_type=AI_DEVICE):
                for warmup_index, (height, width) in enumerate(self._WARMUP_SHAPES):
                    logger.info(f"Warmup InfiniteTalk: {height}x{width}x{num_frames}")
                    transformer_offloaded = True
                    try:
                        self._prepare_warmup_inputs(warmup_index, height, width, num_frames)
                        self.init_run()
                        for segment_idx in range(2):
                            self.init_run_segment(segment_idx)
                            transformer_offloaded = not model_offload
                            for step_index in range(min(self._WARMUP_STEP_COUNT, self.scheduler.infer_steps)):
                                self.scheduler.step_pre(step_index)
                                self.model.infer(self.dit_inputs)
                                if not bool(torch.isfinite(self.scheduler.noise_pred).all()):
                                    raise RuntimeError("InfiniteTalk warmup produced non-finite outputs")
                                self.scheduler.step_post()

                            if model_offload:
                                self.model.to_cpu()
                                transformer_offloaded = True

                            videos = self.run_vae_decoder(self.scheduler.latents)
                            if segment_idx == 0:
                                self.cond_frame = videos[:, :, -self.motion_frame :].to(dtype=torch.float32, device=AI_DEVICE)
                            del videos
                        torch_device_module.synchronize()
                    finally:
                        if not transformer_offloaded:
                            with suppress(Exception):
                                self.model.to_cpu()
                        self.clear_warmup_state()
        finally:
            np.random.set_state(numpy_rng)
            random.setstate(python_rng)

        logger.info("[Warmup] Warmup completed")
        self._maybe_freeze_gc()

    def _prepare_warmup_inputs(self, warmup_index, height, width, num_frames):
        self.input_info = self.get_input_info_type("s2v")(
            task="s2v",
            seed=0,
            prompt=self._WARMUP_PROMPTS[warmup_index],
            size=[height, width],
            num_frames=num_frames,
            return_result_tensor=True,
        )
        self.src_h = self.target_h = height
        self.src_w = self.target_w = width
        self.input_data = {}
        # Reuse the static-frame cache without reading a user image or applying resolution buckets.
        self.cond_file_path = self.cond_static_image_path = ""
        self.cond_static_image = Image.new("RGB", (width, height), color=0)
        human_num = 2 if self.adapter_mode == "multi" else 1
        silence = np.zeros(math.ceil(2 * num_frames * self.audio_sample_rate / self.target_fps), dtype=np.float32)
        self.inputs = {
            "text_encoder_output": self.run_text_encoder(self.input_info),
            "full_audio_embs": [self.audio_encoder.infer(silence) for _ in range(human_num)],
            "human_num": human_num,
        }

    def clear_warmup_state(self):
        try:
            if self.config.get("cpu_offload", False) and self.config.get("offload_granularity", "block") == "block":
                self.model.pre_weight.to_cpu()
                self.model.transformer_weights.non_block_weights_to_cpu()
                self.model.transformer_infer.offload_manager.need_init_first_buffer = True
            self.model.pre_infer.clear_request_rope_cache()
            self.model.transformer_infer.cos_sin = None
            self.model.transformer_infer.rope_positions = None
            self.model.transformer_infer.audio_attn_cu_seqlens_q = None
            self.model.transformer_infer.audio_attn_cu_seqlens_kv = None
            self.vae_encoder.model.clear_cache()
            if self.config.get("vae_cpu_offload", self.config.get("cpu_offload", False)):
                self.vae_encoder.to_cpu()
            if self.vae_decoder is not self.vae_encoder and not self.config.get("use_tae", False):
                self.vae_decoder.model.clear_cache()
                if self.config.get("vae_cpu_offload", self.config.get("cpu_offload", False)):
                    self.vae_decoder.to_cpu()
        finally:
            self.end_run()
            self.input_info = None
            self.input_data = None
            self.cond_file_path = None

    def load_vae(self):
        encoder, decoder = super().load_vae()
        if self.config.get("vae_use_compile", False):
            if not isinstance(encoder, WanVAE) or decoder is not encoder:
                raise ValueError("InfiniteTalk vae_use_compile requires the native Wan 2.1 encoder and decoder")
            encoder.compile()
        return encoder, decoder

    def check_segment_reuse_support(self):
        pass

    def init_modules(self):
        logger.info("Initializing InfiniteTalk runner modules...")
        self.load_model()
        if path := self.config.get("multi_adapter_path", None):
            if self.adapter_mode != "single":
                raise ValueError("multi_adapter_path requires a single base adapter")
            self.model.cache_multi_adapter(path)
        self.model.set_scheduler(self.scheduler)
        self.run_input_encoder = self._run_input_encoder_local_s2v
        self.config.lock()

    def switch_adapter(self, mode):
        if self.adapter_mode == mode:
            return
        self.model.switch_adapter(mode)
        self.adapter_mode = mode
        logger.info(f"InfiniteTalk switched to {mode} adapter")

    @ProfilingContext4DebugL2("Load models")
    def load_model(self):
        self.model = self.load_transformer()
        self.text_encoders = self.load_text_encoder()
        self.image_encoder = self.load_image_encoder()
        self.vae_encoder, self.vae_decoder = self.load_vae()
        self.audio_encoder = self.load_audio_encoder()
        self.vsr_model = None

    def load_transformer(self):
        return WanInfiniteTalkModel(self.config["model_path"], self.config, self.init_device)

    def load_audio_encoder(self):
        audio_encoder_path = self.config.get("audio_encoder_path", None)
        if audio_encoder_path is None:
            raise ValueError("InfiniteTalk requires audio_encoder_path in config.")
        device = self.config.get("wav2vec_device", "cpu")
        return InfiniteTalkAudioEncoder(audio_encoder_path, device=device, fps=self.target_fps, sample_rate=self.audio_sample_rate)

    @ProfilingContext4DebugL1(
        "Run Text Encoder",
        recorder_mode=GET_RECORDER_MODE(),
        metrics_func=monitor_cli.lightx2v_run_text_encode_duration,
        metrics_labels=["InfiniteTalkRunner"],
    )
    def run_text_encoder(self, input_info):
        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            self.text_encoders = self.load_text_encoder()

        prompt = input_info.prompt
        if GET_RECORDER_MODE():
            monitor_cli.lightx2v_input_prompt_len.observe(len(prompt))

        context = self.text_encoders[0].infer([prompt])
        context = torch.stack([torch.cat([u, u.new_zeros(self.config["text_len"] - u.size(0), u.size(1))]) for u in context])
        if self.config.get("enable_cfg", False) and self.config.get("enable_text_cfg", True):
            context_null = self.text_encoders[0].infer([input_info.negative_prompt])
            context_null = torch.stack([torch.cat([u, u.new_zeros(self.config["text_len"] - u.size(0), u.size(1))]) for u in context_null])
        else:
            context_null = None

        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            del self.text_encoders[0]
            torch_device_module.empty_cache()
            gc.collect()

        return {
            "context": context,
            "context_null": context_null,
        }

    def _load_input_data(self):
        cfg_input = self.config.get("infinitetalk_input", None)
        if cfg_input is not None:
            data = dict(cfg_input)
            data["cond_audio"] = dict(data["cond_audio"])
        else:
            cond_audio = self.config.get("cond_audio", None)
            mask_files = {}
            bbox = None
            if cond_audio is not None:
                cond_audio = dict(cond_audio)
            else:
                audio_path = self.input_info.audio_path
                if len(audio_path) == 1 and os.path.isdir(audio_path[0]):
                    cond_audio, mask_files, bbox = self._load_directory_audio_input(audio_path[0])
                else:
                    cond_audio = {f"person{idx + 1}": path for idx, path in enumerate(audio_path)}

            cond_video = self.input_info.video_path or self.input_info.image_path or self.config.get("cond_video", "") or get_input_value(self.config, "image_path", "")
            data = {
                "prompt": getattr(self.input_info, "prompt", "") or get_input_value(self.config, "prompt", ""),
                "cond_video": cond_video,
                "cond_audio": cond_audio,
            }
            if mask_files:
                data["mask_files"] = mask_files
            if bbox:
                data["bbox"] = bbox
            if self.config.get("audio_type", None):
                data["audio_type"] = self.config["audio_type"]
            if self.config.get("bbox", None):
                data["bbox"] = self.config["bbox"]

        input_cond_video = self.input_info.video_path or self.input_info.image_path
        if input_cond_video:
            data["cond_video"] = input_cond_video

        if not data.get("prompt"):
            raise ValueError("InfiniteTalk requires prompt from --prompt or config infinitetalk_input/prompt.")
        if not data.get("cond_video"):
            raise ValueError("InfiniteTalk requires cond_video from --video_path, --image_path, or config.")
        if not data.get("cond_audio"):
            raise ValueError("InfiniteTalk requires cond_audio from --audio_path or config.")

        return data

    @staticmethod
    def _person_sort_key(person_name):
        suffix = str(person_name or "").replace("person", "")
        return int(suffix) if suffix.isdigit() else 9999

    @classmethod
    def _sorted_person_items(cls, person_map):
        return sorted(person_map.items(), key=lambda item: cls._person_sort_key(item[0]))

    def _load_directory_audio_input(self, audio_dir):
        config_path = os.path.join(audio_dir, "config.json")
        if not os.path.exists(config_path):
            raise ValueError(f"InfiniteTalk audio directory requires config.json: {audio_dir}")

        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

        talk_objects = config.get("talk_objects") or []
        if not isinstance(talk_objects, list) or not talk_objects:
            raise ValueError(f"InfiniteTalk audio directory config.json must contain non-empty talk_objects: {config_path}")

        cond_audio = {}
        mask_files = {}
        bbox = {}
        for idx, item in enumerate(talk_objects):
            if not isinstance(item, dict):
                raise ValueError(f"Invalid talk object at index {idx}: {item!r}")

            person_name = item.get("person") or item.get("name") or f"person{idx + 1}"
            audio_name = item.get("audio")
            if not audio_name:
                raise ValueError(f"Missing audio in talk object {person_name}: {item!r}")
            cond_audio[person_name] = os.path.join(audio_dir, audio_name)

            mask_name = item.get("mask")
            if mask_name:
                mask_files[person_name] = os.path.join(audio_dir, mask_name)

            person_bbox = item.get("bbox")
            if person_bbox:
                bbox[person_name] = person_bbox

        if self.adapter_mode == "multi" and len(cond_audio) == 1 and (mask_files or bbox):
            existing_person = next(iter(cond_audio))
            dummy_person = "person2" if existing_person == "person1" else f"{existing_person}_dummy"
            cond_audio[dummy_person] = "None"
            bbox[dummy_person] = [0, 0, 2, 2]
            logger.info("InfiniteTalk multi mode added dummy silent person for single masked talk_object input.")

        return cond_audio, mask_files, bbox

    @staticmethod
    def _loudness_norm(audio_array, sr=16000, lufs=-23):
        if pyln is None:
            return audio_array
        meter = pyln.Meter(sr)
        loudness = meter.integrated_loudness(audio_array)
        if abs(loudness) > 100:
            return audio_array
        return pyln.normalize.loudness(audio_array, loudness, lufs)

    def _extract_audio_from_video(self, filename):
        audio_dir = self.config.get("audio_save_dir", os.path.join(os.getcwd(), "save_results", "infinitetalk_audio"))
        os.makedirs(audio_dir, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="infinitetalk-", dir=audio_dir) as directory:
            raw_audio_path = os.path.join(directory, "audio.wav")
            cmd = [ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(filename), "-vn", "-acodec", "pcm_s16le", "-ar", str(self.audio_sample_rate), "-ac", "2", raw_audio_path]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return self._load_audio_array(raw_audio_path)

    def _load_audio_array(self, audio_path):
        if _is_video(audio_path):
            return self._extract_audio_from_video(audio_path)
        if librosa is not None:
            audio_array, sr = librosa.load(audio_path, sr=self.audio_sample_rate)
            return self._loudness_norm(audio_array, sr)

        audio_tensor, sr = load_audio_file(audio_path)
        audio_tensor = audio_tensor.float().mean(0)
        if sr != self.audio_sample_rate:
            target_len = int(round(audio_tensor.numel() * self.audio_sample_rate / sr))
            audio_tensor = F.interpolate(audio_tensor.view(1, 1, -1), size=target_len, mode="linear", align_corners=True).view(-1)
        return self._loudness_norm(audio_tensor.cpu().numpy(), self.audio_sample_rate)

    @staticmethod
    def _pad_audio_array(audio_array, target_len):
        if audio_array.shape[0] >= target_len:
            return audio_array[:target_len]
        padding = np.zeros(target_len - audio_array.shape[0], dtype=audio_array.dtype)
        return np.concatenate([audio_array, padding])

    def _audio_prepare_many(self, audio_paths, audio_type):
        speeches = [None if audio_path == "None" else self._load_audio_array(audio_path) for audio_path in audio_paths]
        available_speeches = [speech for speech in speeches if speech is not None]

        if not available_speeches:
            raise ValueError("InfiniteTalk requires at least one non-empty person audio.")

        first_speech = available_speeches[0]
        if audio_type == "para":
            target_len = max(speech.shape[0] for speech in available_speeches)
            prepared = [self._pad_audio_array(speech, target_len) if speech is not None else np.zeros(target_len, dtype=first_speech.dtype) for speech in speeches]
        elif audio_type == "add":
            lengths = [speech.shape[0] if speech is not None else 0 for speech in speeches]
            target_len = sum(lengths)
            prepared = []
            offset = 0
            for speech, length in zip(speeches, lengths):
                track = np.zeros(target_len, dtype=first_speech.dtype)
                if speech is not None and length > 0:
                    track[offset : offset + length] = speech[:length]
                prepared.append(track)
                offset += length
        else:
            raise ValueError(f"Unsupported InfiniteTalk audio_type: {audio_type}")

        return prepared, np.sum(np.stack(prepared, axis=0), axis=0)

    def _remove_cond_video_temp_path(self):
        cond_video_temp_path = self.cond_video_temp_path
        self.cond_video_temp_path = None
        if cond_video_temp_path and os.path.isfile(cond_video_temp_path):
            try:
                os.remove(cond_video_temp_path)
            except OSError as exc:
                logger.warning(f"Failed to remove temporary cond_video file {cond_video_temp_path}: {exc}")

    @staticmethod
    def _get_video_codec(video_path):
        try:
            result = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=codec_name",
                    "-of",
                    "default=nw=1:nk=1",
                    video_path,
                ],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            return result.stdout.strip()
        except Exception as exc:
            logger.warning(f"Failed to probe video codec for {video_path}: {exc}")
            return ""

    def _prepare_cond_video_path(self, cond_video):
        if not _is_video(cond_video):
            return cond_video

        codec = self._get_video_codec(cond_video)
        if codec != "av1":
            return cond_video

        fd, output_video_path = tempfile.mkstemp(prefix="infinitetalk_input_h264_", suffix=".mp4")
        os.close(fd)
        cmd = [
            ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-i",
            cond_video,
            "-c:v",
            "libx264",
            "-c:a",
            "copy",
            output_video_path,
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            if os.path.exists(output_video_path):
                os.remove(output_video_path)
            raise
        self.cond_video_temp_path = output_video_path
        logger.info(f"Converted AV1 cond_video to H.264: {output_video_path}")
        return output_video_path

    @ProfilingContext4DebugL2("Run Audio Encoder")
    def _prepare_audio_embeddings(self, input_data):
        audio_paths = [path for _, path in self._sorted_person_items(input_data["cond_audio"])]
        if len(audio_paths) == 1:
            mixed_audio = self._load_audio_array(audio_paths[0])
            speeches = [mixed_audio]
        else:
            speeches, mixed_audio = self._audio_prepare_many(audio_paths, input_data.get("audio_type", "para"))
        self.video_audio_array = np.asarray(mixed_audio, dtype=np.float32)
        return [self.audio_encoder.infer(track) for track in speeches]

    def reuse_key(self):
        return {
            "adapter_mode": self.adapter_mode,
            "prompt": self.input_info.prompt,
            "negative_prompt": self.input_info.negative_prompt,
            "cond_audio": self.input_data["cond_audio"],
            "audio_type": self.input_data.get("audio_type", "para"),
            "cond_video": self.input_data["cond_video"],
            "mask_files": self.input_data.get("mask_files") or {},
            "bbox": self.input_data.get("bbox") or {},
            "num_frames": self.resolve_frame_num(),
            "video_duration": self._resolve_video_duration(),
            "infer_steps": self.config["infer_steps"],
            "size": list(self.input_info.size),
            "target_fps": self.target_fps,
            "motion_frame": self.config.get("motion_frame", 9),
        }

    def load_reused_inputs(self):
        cached = self.load_reuse_state(map_location="cpu")
        inputs = cached["inputs"]
        inputs["text_encoder_output"] = {name: value.to(AI_DEVICE) if value is not None else None for name, value in inputs["text_encoder_output"].items()}
        self.video_audio_array = cached["video_audio_array"].numpy()
        logger.info("[Reuse] Loaded InfiniteTalk input encoder output from disk")
        return inputs

    def save_reuse_inputs(self):
        inputs = {
            "text_encoder_output": {name: value.detach().cpu() if value is not None else None for name, value in self.inputs["text_encoder_output"].items()},
            "full_audio_embs": [value.detach().cpu() for value in self.inputs["full_audio_embs"]],
            "human_num": self.inputs["human_num"],
        }
        torch.save(
            {
                "inputs": inputs,
                "video_audio_array": torch.as_tensor(self.video_audio_array),
            },
            self.reuse_inputs_path(self.reuse_cache_stage_dir),
        )

    def prepare_reuse_output(self):
        super().prepare_reuse_output()
        if self.final_result_path is not None and is_main_process():
            self.work_result_path = self.final_result_path.with_name(f".infinitetalk-{uuid4().hex}.mp4")

    def stage_reuse_cache(self):
        super().stage_reuse_cache()
        if not is_main_process():
            return

        for boundary_idx in range(self.reuse_prefix_segments):
            name = f"boundary_{boundary_idx:05d}.pt"
            shutil.copy2(os.path.join(self.reuse_cache_dir, name), os.path.join(self.reuse_cache_stage_dir, name))

    def load_cached_motion_latent(self, boundary_idx):
        path = os.path.join(self.reuse_cache_dir, f"boundary_{boundary_idx:05d}.pt")
        logger.info(f"[Reuse] Loading InfiniteTalk boundary latent: {path}")
        return torch.load(path, map_location=AI_DEVICE, weights_only=True)

    def save_motion_latent(self, boundary_idx, latent_motion_frames):
        if self.reuse_cache_stage_dir is None or not is_main_process():
            return
        path = os.path.join(self.reuse_cache_stage_dir, f"boundary_{boundary_idx:05d}.pt")
        torch.save(latent_motion_frames.detach().cpu(), path)

    def merge_reused_video(self):
        prefix_frames = self.reuse_prefix_frame_count()
        filter_graph = ";".join(
            [
                f"[0:v]trim=end_frame={prefix_frames},setpts=PTS-STARTPTS[prefix]",
                "[1:v]setpts=PTS-STARTPTS[suffix]",
                "[prefix][suffix]concat=n=2:v=1:a=0[video]",
            ]
        )
        with atomic_video_output(self.work_result_path) as merged_video_path:
            subprocess.run(
                [
                    ffmpeg.get_ffmpeg_exe(),
                    "-y",
                    "-i",
                    self.previous_result_path,
                    "-i",
                    self.work_result_path,
                    "-filter_complex",
                    filter_graph,
                    "-map",
                    "[video]",
                    "-map",
                    "0:a?",
                    "-c:v",
                    "libx264",
                    *x264_ffmpeg_args(),
                    "-r",
                    str(self.target_fps),
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "copy",
                    merged_video_path,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

    def commit_reuse_result(self):
        if self.reuse_prefix_segments and is_main_process():
            self.merge_reused_video()
        super().commit_reuse_result()

    def _close_cond_video_reader(self):
        if self.cond_video_reader is not None:
            del self.cond_video_reader
            self.cond_video_reader = None
        self.cond_video_reader_path = None

    def _clear_cond_frame_source(self):
        self._close_cond_video_reader()
        self.cond_static_image = None
        self.cond_static_image_path = None
        self.cond_frame_cache.clear()
        gc.collect()

    def _get_cond_video_reader(self, video_path):
        if VideoReader is None:
            raise ImportError("decord is required for InfiniteTalk video cond_video inputs.")
        if self.cond_video_reader is None or self.cond_video_reader_path != video_path:
            self._close_cond_video_reader()
            self.cond_video_reader = VideoReader(video_path, ctx=cpu(0))
            self.cond_video_reader_path = video_path
        return self.cond_video_reader

    def _cache_cond_frame(self, frame_id, image):
        cache_size = int(self.config.get("cond_frame_cache_size", 2))
        if cache_size <= 0:
            return image
        self.cond_frame_cache[frame_id] = image
        while len(self.cond_frame_cache) > cache_size:
            self.cond_frame_cache.pop(next(iter(self.cond_frame_cache)))
        return image

    def _extract_specific_frame(self, video_path, frame_id):
        if not _is_video(video_path):
            if self.cond_static_image is None or self.cond_static_image_path != video_path:
                self.cond_static_image = Image.open(video_path).convert("RGB")
                self.cond_static_image_path = video_path
            return self.cond_static_image

        frame_id = max(int(frame_id), 0)
        cached_frame = self.cond_frame_cache.get(frame_id)
        if cached_frame is not None:
            return cached_frame

        vr = self._get_cond_video_reader(video_path)
        if frame_id < len(vr):
            frame = vr[frame_id].asnumpy()
        else:
            frame = vr[-1].asnumpy()
        return self._cache_cond_frame(frame_id, Image.fromarray(frame))

    def _get_cond_video_duration(self, video_path):
        self.cond_video_fps = None
        self.cond_video_frame_count = None
        if not _is_video(video_path):
            return None
        vr = self._get_cond_video_reader(video_path)
        frame_count = len(vr)
        fps = float(vr.get_avg_fps() or self.target_fps)
        if frame_count <= 0 or fps <= 0:
            return None
        self.cond_video_fps = fps
        self.cond_video_frame_count = frame_count
        return frame_count / fps

    def _map_target_frame_to_cond_frame(self, frame_id):
        if self.cond_video_fps is None or self.cond_video_fps <= 0 or self.target_fps <= 0:
            source_frame_id = int(frame_id)
        else:
            target_time = float(frame_id) / float(self.target_fps)
            source_frame_id = int(round(target_time * float(self.cond_video_fps)))

        if self.cond_video_frame_count is not None and self.cond_video_frame_count > 0:
            source_frame_id = min(source_frame_id, int(self.cond_video_frame_count) - 1)
        return max(0, source_frame_id)

    @staticmethod
    def _resize_and_centercrop(cond_image, target_size):
        if isinstance(cond_image, torch.Tensor):
            _, orig_h, orig_w = cond_image.shape
        else:
            orig_h, orig_w = cond_image.height, cond_image.width

        target_h, target_w = target_size
        scale = max(target_h / orig_h, target_w / orig_w)
        final_h = math.ceil(scale * orig_h)
        final_w = math.ceil(scale * orig_w)

        if isinstance(cond_image, torch.Tensor):
            resized = F.interpolate(cond_image.unsqueeze(0), size=(final_h, final_w), mode="nearest").contiguous()
            return TF.center_crop(resized, target_size).squeeze(0)

        resized = cond_image.resize((final_w, final_h), resample=Image.BILINEAR)
        resized_tensor = torch.from_numpy(np.array(resized))[None].permute(0, 3, 1, 2).contiguous()
        cropped = TF.center_crop(resized_tensor, target_size)
        return cropped[:, :, None, :, :]

    def _select_target_size(self, image):
        bucket_config = ASPECT_RATIO_960 if self.config.get("infinitetalk_size", "infinitetalk-720") == "infinitetalk-720" else ASPECT_RATIO_627
        src_h, src_w = image.height, image.width
        ratio = src_h / src_w
        closest_bucket = sorted(list(bucket_config.keys()), key=lambda x: abs(float(x) - ratio))[0]
        target_h, target_w = bucket_config[closest_bucket][0]
        return src_h, src_w, target_h, target_w

    def _prepare_cond_image(self, frame_id):
        source_frame_id = self._map_target_frame_to_cond_frame(frame_id) if _is_video(self.cond_file_path) else frame_id
        image = self._extract_specific_frame(self.cond_file_path, source_frame_id)
        image = self._resize_and_centercrop(image, (self.target_h, self.target_w))
        image = image.float() / 255.0
        image = (image - 0.5) * 2
        return image.to(AI_DEVICE)

    def _build_ref_target_masks(self, human_num, latent_h, latent_w):
        human_masks = []
        mask_files = self.input_data.get("mask_files") or {}
        bbox = self.input_data.get("bbox") or {}
        if mask_files or bbox:
            person_items = self._sorted_person_items(self.input_data.get("cond_audio", {}))[:human_num]
            if len(person_items) < human_num:
                raise ValueError("InfiniteTalk multi-person input requires one mask file or bbox for each person audio.")
            background_mask = torch.zeros([self.src_h, self.src_w])

            for person_name, _ in person_items:
                if person_name in mask_files:
                    mask_image = Image.open(mask_files[person_name]).convert("L")
                    if mask_image.size != (self.src_w, self.src_h):
                        mask_image = mask_image.resize((self.src_w, self.src_h), resample=Image.NEAREST)
                    mask_array = np.array(mask_image)
                    human_mask = torch.from_numpy((mask_array > 127).astype(np.float32))
                elif person_name in bbox:
                    x_min, y_min, x_max, y_max = bbox[person_name]
                    x_min = max(0, min(self.src_w - 1, int(x_min)))
                    y_min = max(0, min(self.src_h - 1, int(y_min)))
                    x_max = max(x_min + 1, min(self.src_w, int(math.ceil(x_max))))
                    y_max = max(y_min + 1, min(self.src_h, int(math.ceil(y_max))))
                    human_mask = torch.zeros([self.src_h, self.src_w])
                    human_mask[y_min:y_max, x_min:x_max] = 1
                else:
                    raise ValueError("InfiniteTalk multi-person input requires one mask file or bbox for each person audio.")

                background_mask += human_mask
                human_masks.append(human_mask)
        elif human_num == 1:
            background_mask = torch.ones([self.src_h, self.src_w])
            human_mask1 = torch.ones([self.src_h, self.src_w])
            human_mask2 = torch.ones([self.src_h, self.src_w])
            human_masks = [human_mask1, human_mask2, background_mask]
        else:
            if human_num > 2:
                raise ValueError("InfiniteTalk 3+ person input requires mask_files or bbox for each person.")
            face_scale = float(self.config.get("face_scale", 0.05))
            x_min, x_max = int(self.src_h * face_scale), int(self.src_h * (1 - face_scale))
            human_mask1 = torch.zeros([self.src_h, self.src_w])
            human_mask2 = torch.zeros([self.src_h, self.src_w])
            background_mask = torch.zeros([self.src_h, self.src_w])
            lefty_min, lefty_max = int((self.src_w // 2) * face_scale), int((self.src_w // 2) * (1 - face_scale))
            righty_min = int((self.src_w // 2) * face_scale + (self.src_w // 2))
            righty_max = int((self.src_w // 2) * (1 - face_scale) + (self.src_w // 2))
            human_mask1[x_min:x_max, lefty_min:lefty_max] = 1
            human_mask2[x_min:x_max, righty_min:righty_max] = 1
            background_mask += human_mask1 + human_mask2
            human_masks = [human_mask1, human_mask2]

        background_mask = torch.where(background_mask > 0, torch.tensor(0), torch.tensor(1))
        human_masks.append(background_mask)

        masks = torch.stack(human_masks, dim=0)
        masks = self._resize_and_centercrop(masks, (self.target_h, self.target_w))
        masks = F.interpolate(masks.unsqueeze(0), size=(latent_h, latent_w), mode="nearest").squeeze(0)
        masks = (masks > 0).float().to(AI_DEVICE)
        logger.info(f"InfiniteTalk ref_target_masks built: human_num={human_num}, mask_shape={tuple(masks.shape)}")
        return masks

    def _prepare_input_data(self, input_data):
        if self.input_info.prompt:
            input_data["prompt"] = self.input_info.prompt
        self.input_info.prompt = input_data["prompt"]

        self.input_data = input_data
        self.cond_file_path = self._prepare_cond_video_path(input_data["cond_video"])
        self._clear_cond_frame_source()
        logger.info(f"InfiniteTalk cond_video: {input_data['cond_video']}")
        self.cond_video_duration = self._get_cond_video_duration(self.cond_file_path)
        first_image = self._extract_specific_frame(self.cond_file_path, 0)
        self.src_h, self.src_w, self.target_h, self.target_w = self._select_target_size(first_image)
        self.input_info.size = [self.target_h, self.target_w]

    @ProfilingContext4DebugL2("Run Encoders")
    def _run_input_encoder_local_s2v(self):
        full_audio_embs = self._prepare_audio_embeddings(self.input_data)
        if any(audio_emb.shape[0] <= 0 for audio_emb in full_audio_embs):
            raise ValueError("InfiniteTalk audio embeddings must be non-empty.")

        text_encoder_output = self.run_text_encoder(self.input_info)
        return {
            "text_encoder_output": text_encoder_output,
            "full_audio_embs": full_audio_embs,
            "human_num": len(full_audio_embs),
        }

    @ProfilingContext4DebugL2("Slice segment audio embeddings")
    def _slice_audio_embeddings(self, full_audio_embs, audio_start_idx, audio_end_idx):
        indices = (torch.arange(2 * 2 + 1) - 2) * 1
        audio_embs = []
        for full_audio_emb in full_audio_embs:
            center_indices = torch.arange(audio_start_idx, audio_end_idx, 1).unsqueeze(1) + indices.unsqueeze(0)
            center_indices = torch.clamp(center_indices, min=0, max=full_audio_emb.shape[0] - 1)
            audio_embs.append(full_audio_emb[center_indices][None])
        return torch.concat(audio_embs, dim=0).to(AI_DEVICE, GET_DTYPE())

    @ProfilingContext4DebugL2("Run condition VAE Encoder")
    def _build_vae_encoder_out(self, cond_image, frame_num):
        video_frames = torch.zeros(1, cond_image.shape[1], frame_num - cond_image.shape[2], self.target_h, self.target_w, device=AI_DEVICE)
        padding_frames = torch.concat([cond_image, video_frames], dim=2)
        y = self.vae_encoder.encode(padding_frames.to(GET_DTYPE())).to(GET_DTYPE())

        latent_h, latent_w = y.shape[-2:]
        msk = torch.ones(1, frame_num, latent_h, latent_w, device=AI_DEVICE)
        msk[:, 1:] = 0
        msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
        msk = msk.view(1, msk.shape[1] // 4, 4, latent_h, latent_w)
        msk = msk.transpose(1, 2).to(GET_DTYPE())[0]
        return torch.concat([msk, y], dim=0)

    def _build_clip_context(self, cond_image):
        if not self.config.get("use_image_encoder", True):
            return None
        return self.run_image_encoder(cond_image[:, :, -1])

    def _get_segment_condition_encodings(self):
        cache_enabled = self.config.get("cache_condition_encoders", False) and not _is_video(self.cond_file_path)
        cached = getattr(self, "_condition_encoder_cache", None)
        if cache_enabled and cached is not None:
            logger.debug("Reusing request-local InfiniteTalk image condition encodings")
            return cached
        encodings = (
            self._build_clip_context(self.cond_image),
            self._build_vae_encoder_out(self.cond_image, self.frame_num),
        )
        if cache_enabled:
            self._condition_encoder_cache = encodings
        return encodings

    def _run_dit_clip(self, dit_inputs):
        infer_steps = self.scheduler.infer_steps
        for step_index in range(infer_steps):
            self.check_stop()
            logger.info(f"==> step_index: {step_index + 1} / {infer_steps}")
            with ProfilingContext4DebugL1("step_pre"):
                self.scheduler.step_pre(step_index)
            with ProfilingContext4DebugL1("infer_main"):
                self.model.infer(dit_inputs)
            with ProfilingContext4DebugL1("step_post"):
                self.scheduler.step_post()

    def _resolve_video_duration(self):
        video_duration = self.input_info.video_duration
        if video_duration is None:
            video_duration = get_input_value(self.config, "video_duration", None)
        if video_duration is None:
            return None
        return float(video_duration)

    def resolve_frame_num(self):
        frame_num = self.input_info.num_frames
        if frame_num is None or frame_num <= 0:
            frame_num = get_input_value(self.config, "num_frames")
        return int(frame_num)

    def _resolve_expected_frames(self):
        audio_frames = min(int(audio_emb.shape[0]) for audio_emb in self.full_audio_embs)
        if audio_frames <= 0:
            raise ValueError("InfiniteTalk audio embeddings must be non-empty.")

        audio_duration = audio_frames / self.target_fps
        max_video_duration = self._resolve_video_duration()

        if self.cond_video_duration is not None:
            final_duration = min(audio_duration, self.cond_video_duration)
            if max_video_duration is not None:
                final_duration = min(final_duration, max_video_duration)
            expected_frames = max(1, int(final_duration * self.target_fps))
            logger.info(
                f"InfiniteTalk duration resolved from audio/ref video/config: "
                f"audio={audio_duration:.3f}s, ref_video={self.cond_video_duration:.3f}s, "
                f"config_video_duration={max_video_duration}, final={expected_frames / self.target_fps:.3f}s"
            )
            return expected_frames

        if max_video_duration is None:
            requested_frames = audio_frames
        else:
            requested_frames = max(1, int(max_video_duration * self.target_fps))

        expected_frames = min(requested_frames, audio_frames)
        if expected_frames < requested_frames:
            logger.warning(f"Input video_duration is greater than actual audio duration, using audio duration instead: audio_duration={audio_duration}, video_duration={max_video_duration}")
        return expected_frames

    def _segment_start_frame(self, segment_idx):
        return segment_idx * self.segment_stride

    def reuse_prefix_frame_count(self):
        if not self.reuse_prefix_segments:
            return 0
        return self._segment_start_frame(self.reuse_prefix_segments) + self.motion_frame

    def _ensure_audio_padding(self, audio_end_idx):
        for idx, full_audio_emb in enumerate(self.full_audio_embs):
            if audio_end_idx < full_audio_emb.shape[0]:
                continue
            miss_length = audio_end_idx - full_audio_emb.shape[0] + 3
            add_audio_emb = torch.flip(full_audio_emb[-miss_length:], dims=[0])
            self.full_audio_embs[idx] = torch.cat([full_audio_emb, add_audio_emb], dim=0)

    def init_run(self):
        self.frame_num = self.resolve_frame_num()
        self.motion_frame = int(self.config.get("motion_frame", 9))
        self.segment_stride = self.frame_num - self.motion_frame
        if self.segment_stride <= 0:
            raise ValueError(f"motion_frame must be smaller than num_frames, got motion_frame={self.motion_frame}, num_frames={self.frame_num}")

        self.full_audio_embs = list(self.inputs["full_audio_embs"])
        self.human_num = int(self.inputs["human_num"])
        self.expected_frames = self._resolve_expected_frames()
        self.seed = self.scheduler.seed_everything(self.input_info.seed)
        logger.info(f"InfiniteTalk seed: {self.seed}")
        logger.info(f"InfiniteTalk expected_frames: {self.expected_frames}, fps: {self.target_fps}, duration: {self.expected_frames / self.target_fps:.3f}s")

        self.cond_image = self._prepare_cond_image(0)
        self._condition_encoder_cache = None
        self.cond_frame = None
        self.gen_video_list = None if self.stream_save_video else []

    def get_video_segment_num(self):
        if self.expected_frames <= self.frame_num:
            self.video_segment_num = 1
        else:
            self.video_segment_num = 1 + math.ceil((self.expected_frames - self.frame_num) / self.segment_stride)
        logger.info(f"InfiniteTalk video segments: {self.video_segment_num}")

    @ProfilingContext4DebugL1(
        "Init run segment",
        recorder_mode=GET_RECORDER_MODE(),
        metrics_func=monitor_cli.lightx2v_run_init_run_segment_duration,
        metrics_labels=["InfiniteTalkRunner"],
    )
    def init_run_segment(self, segment_idx):
        self.segment_idx = segment_idx
        self.is_first_segment = segment_idx == 0
        self.current_motion_frames_num = 1 if self.is_first_segment else self.motion_frame
        self.audio_start_idx = self._segment_start_frame(segment_idx)
        self.audio_end_idx = self.audio_start_idx + self.frame_num
        self._ensure_audio_padding(self.audio_end_idx)

        audio_embs = self._slice_audio_embeddings(self.full_audio_embs, self.audio_start_idx, self.audio_end_idx)
        clip_context, vae_encoder_out = self._get_segment_condition_encodings()
        latent_h, latent_w = vae_encoder_out.shape[-2:]
        cur_motion_frames_latent_num = int(1 + (self.current_motion_frames_num - 1) // 4)

        if not self.is_first_segment and segment_idx == self.reuse_prefix_segments:
            latent_motion_frames = self.load_cached_motion_latent(segment_idx - 1)
        else:
            if self.is_first_segment:
                latent_motion_input = self.cond_image
            else:
                if self.cond_frame is None:
                    raise RuntimeError("InfiniteTalk non-first segment requires previous decoded motion frames.")
                latent_motion_input = self.cond_frame
            with ProfilingContext4DebugL2("Run motion VAE Encoder"):
                latent_motion_frames = self.vae_encoder.encode(latent_motion_input.to(GET_DTYPE()))
            if not self.is_first_segment:
                self.save_motion_latent(segment_idx - 1, latent_motion_frames)

        ref_target_masks = self._build_ref_target_masks(self.human_num, latent_h, latent_w)
        latent_shape = (16, (self.frame_num - 1) // 4 + 1, latent_h, latent_w)
        self.scheduler.prepare(
            seed=self.seed,
            latent_shape=latent_shape,
            latent_motion_frames=latent_motion_frames,
            is_first_clip=self.is_first_segment,
            cur_motion_frames_latent_num=cur_motion_frames_latent_num,
        )
        self.dit_inputs = {
            "text_encoder_output": self.inputs["text_encoder_output"],
            "image_encoder_output": {
                "clip_encoder_out": clip_context,
                "vae_encoder_out": vae_encoder_out,
            },
            "audio_encoder_output": audio_embs,
            "ref_target_masks": ref_target_masks,
        }

    @ProfilingContext4DebugL1("Run segment DiT")
    def run_segment(self, segment_idx=0):
        self._run_dit_clip(self.dit_inputs)
        return self.scheduler.latents

    def _publish_video_segment(self, videos, start_frame):
        if self.va_controller.recorder is None:
            return
        frame_count = videos.shape[2]
        start = round(start_frame * self.audio_sample_rate / self.target_fps)
        end = round((start_frame + frame_count) * self.audio_sample_rate / self.target_fps)
        audio = self._pad_audio_array(self.video_audio_array[start:end], end - start)

        # In-place normalization must leave the next segment's motion frames unchanged.
        video = videos.to(torch.float32, copy=True)
        frames = wan_vae_to_comfy(video)
        self.va_controller.pub_livestream(frames, torch.from_numpy(audio), video, valid_duration=frame_count / self.target_fps)

    @ProfilingContext4DebugL1(
        "End run segment",
        recorder_mode=GET_RECORDER_MODE(),
        metrics_func=monitor_cli.lightx2v_run_end_run_segment_duration,
        metrics_labels=["InfiniteTalkRunner"],
    )
    def end_run_segment(self, segment_idx, latents):
        videos = self.run_vae_decoder(latents).cpu()
        overlap = 0 if self.is_first_segment else self.current_motion_frames_num
        output_videos = videos[:, :, overlap : self.expected_frames - self.audio_start_idx]
        if self.stream_save_video:
            self._publish_video_segment(output_videos, self.audio_start_idx + overlap)
        else:
            self.gen_video_list.append(output_videos)

        if segment_idx < self.video_segment_num - 1:
            self.cond_frame = videos[:, :, -self.motion_frame :].to(torch.float32).to(AI_DEVICE)
            if _is_video(self.cond_file_path):
                self.cond_image = self._prepare_cond_image(self._segment_start_frame(segment_idx + 1))

        del videos
        torch.cuda.empty_cache()
        gc.collect()

    @ProfilingContext4DebugL2("Run DiT + decode")
    def run_main(self):
        self.init_run()
        self.get_video_segment_num()
        if self.reuse_prefix_segments >= self.video_segment_num:
            raise ValueError(f"reuse_prefix_segments must be smaller than the video segment count ({self.video_segment_num})")

        self.stage_reuse_cache()
        output_path = self.work_result_path or self.get_local_output_path()
        if self.stream_save_video:
            with self._video_output(output_path) as video_path:
                self._record_segments(video_path)
        else:
            self._run_segments()
            if self.input_info.return_result_tensor:
                return {"video": self._collect_video_frames()}
            if output_path and is_main_process():
                with self._video_output(output_path) as video_path:
                    frames = self._collect_video_frames()
                    write_rgb_video((frames * 255).to(torch.uint8).numpy(), video_path, self.target_fps, ffmpeg_exe=ffmpeg.get_ffmpeg_exe())
        return {"video": None}

    @contextmanager
    def _video_output(self, output_path):
        if not output_path:
            yield None
            return

        with ExitStack() as stack:
            temporary = None
            video_path = None
            try:
                if is_main_process():
                    temporary = stack.enter_context(atomic_video_output(output_path))
                    video_path = temporary if self.reuse_prefix_segments else temporary.with_name("video.mp4")
            finally:
                # A failed setup must still wake ranks waiting for the recorder path.
                if self.stream_save_video and dist.is_initialized():
                    paths = [video_path]
                    dist.broadcast_object_list(paths, src=0)
                    video_path = paths[0]
            if video_path is None:
                raise RuntimeError(f"Rank 0 failed to prepare InfiniteTalk output: {output_path}")

            yield video_path
            if temporary is not None and not self.reuse_prefix_segments:
                self._mux_audio(video_path, temporary)

    @ProfilingContext4DebugL1("Process after vae decoder")
    def _collect_video_frames(self):
        return wan_vae_to_comfy(torch.cat(self.gen_video_list, dim=2).float())

    def _record_segments(self, video_path):
        # Only one rank initializes the recorder, before the first segment's collectives.
        with _sync_segment_errors():
            input_info = self.input_info
            if video_path is not None:
                self.input_info = replace(input_info, save_result_path=str(video_path))
            try:
                controller = VAController(self)
            finally:
                self.input_info = input_info

        with _sync_segment_errors():
            self.va_controller = controller
            local_recorder = controller.recorder if video_path is not None else None
            try:
                self._run_segments()
            finally:
                # clear() waits for FFmpeg and releases the recorder's process handle.
                process = local_recorder.ffmpeg_process if local_recorder is not None else None
                controller.clear()
                self.va_controller = None

            if local_recorder is not None:
                returncode = process.returncode if process is not None else None
                if returncode != 0:
                    raise RuntimeError(f"InfiniteTalk recording failed (FFmpeg exit code: {returncode})")

    def _run_segments(self):
        start_segment = self.reuse_prefix_segments
        if start_segment:
            if _is_video(self.cond_file_path):
                self.cond_image = self._prepare_cond_image(self._segment_start_frame(start_segment))
            self.scheduler.begin_request()

        for segment_idx in range(start_segment, self.video_segment_num):
            logger.info(f"start InfiniteTalk segment {segment_idx + 1}/{self.video_segment_num}")
            with ProfilingContext4DebugL1(f"segment end2end {segment_idx + 1}/{self.video_segment_num}"):
                self.check_stop()
                self.init_run_segment(segment_idx)
                latents = self.run_segment(segment_idx)
                self.check_stop()
                # The last recorded segment is checked together with recorder shutdown.
                last_recorded_segment = self.stream_save_video and segment_idx == self.video_segment_num - 1
                with nullcontext() if last_recorded_segment else _sync_segment_errors():
                    self.end_run_segment(segment_idx, latents)

    def _mux_audio(self, video_path, output_path):
        audio_paths = [path for path in self.input_data["cond_audio"].values() if path != "None"]
        if len(audio_paths) == 1 and os.path.isfile(audio_paths[0]):
            audio_path = audio_paths[0]
        else:
            import soundfile as sf

            audio_path = output_path.with_name("audio.wav")
            sf.write(audio_path, self.video_audio_array, self.audio_sample_rate)

        write_muxed_mp4(video_path, audio_path, output_path, audio_map="1:a:0", timeout=600)
        logger.info(f"Muxed audio from {audio_path}")

    def end_run(self):
        self._clear_cond_frame_source()
        self._remove_cond_video_temp_path()
        self.video_audio_array = None
        self.stream_save_video = False
        self.inputs = None
        self.dit_inputs = None
        self.cond_image = None
        self._condition_encoder_cache = None
        self.cond_frame = None
        self.full_audio_embs = None
        self.gen_video_list = None
        self.scheduler.clear()
        self.model.pre_infer.clear_request_rope_cache()
        torch.cuda.empty_cache()
        gc.collect()

    @ProfilingContext4DebugL1(
        "RUN pipeline",
        recorder_mode=GET_RECORDER_MODE(),
        metrics_func=monitor_cli.lightx2v_worker_request_duration,
        metrics_labels=["InfiniteTalkRunner"],
    )
    def run_pipeline(self, input_info):
        if GET_RECORDER_MODE():
            monitor_cli.lightx2v_worker_request_count.inc()
        self.input_info = input_info
        input_data = self._load_input_data()
        output_path = self.get_local_output_path()
        save_video = bool(input_info.save_result_path and not input_info.return_result_tensor)
        self.stream_save_video = save_video and self.config.get("stream_save_video", True)
        if output_path:
            if not output_path.lower().endswith(".mp4"):
                raise ValueError("InfiniteTalk local output requires an .mp4 path")
            output = resolve_video_output_path(output_path)
            if output.is_file():
                for source in (input_data["cond_video"], *input_info.audio_path, *input_data["cond_audio"].values()):
                    if os.path.isfile(source) and output.samefile(source):
                        raise ValueError(f"InfiniteTalk output would overwrite input: {source}")
        elif save_video and not self.stream_save_video:
            raise ValueError("InfiniteTalk remote output requires stream_save_video=true")
        self.prepare_reuse_output()

        try:
            try:
                self._prepare_input_data(input_data)
                self.inputs = self.load_reused_inputs() if self.reuse else self.run_input_encoder()
                result = self.run_main()
            finally:
                self.end_run()
            self.commit_reuse_result()
        except Exception:
            self.discard_reuse_result()
            raise
        if GET_RECORDER_MODE():
            monitor_cli.lightx2v_worker_request_success.inc()
        return result
