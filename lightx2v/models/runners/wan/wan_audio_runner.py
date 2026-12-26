import gc
import hashlib
import io
import json
import os
import warnings
from collections import deque
from contextlib import nullcontext, suppress
from dataclasses import dataclass
from math import gcd
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torchaudio as ta
import torchvision.transforms.functional as TF
from PIL import Image, ImageCms, ImageOps
from einops import rearrange
from loguru import logger

from lightx2v.models.input_encoders.hf.seko_audio.audio_adapter import AudioAdapter, CausalAudioSlidingProcessor
from lightx2v.models.input_encoders.hf.seko_audio.audio_encoder import SekoAudioEncoderModel
from lightx2v.models.networks.wan.audio_model import WanAudioARModel, WanAudioModel
from lightx2v.models.runners.autoregressive_runner import AutoregressiveRunnerMixin
from lightx2v.models.runners.wan.input_info import WanAudioState
from lightx2v.models.runners.wan.streaming_vae import WanStreamingVAERunnerMixin
from lightx2v.models.runners.wan.wan_runner import WanRunner, build_wan_model_with_lora
from lightx2v.models.schedulers.wan.audio.scheduler import EulerScheduler, WanAudioARScheduler
from lightx2v.server.metrics import monitor_cli
from lightx2v.utils.async_vae import AsyncVAEChunkDecoder
from lightx2v.utils.audio_io import load_audio_file
from lightx2v.utils.envs import *
from lightx2v.utils.parallel import sync_rank_errors
from lightx2v.utils.profiler import *
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v.utils.request_defaults import get_input_value
from lightx2v.utils.utils import fixed_shape_resize, isotropic_crop_resize, load_weights, wan_vae_to_comfy
from lightx2v.utils.va_controller import VAController
from lightx2v_platform.base.global_var import AI_DEVICE

warnings.filterwarnings("ignore", category=UserWarning, module="torchaudio")
warnings.filterwarnings("ignore", category=UserWarning, module="torchvision.io")


def resize_image(img, resize_mode="adaptive", bucket_shape=None, fixed_area=None, size=None):
    assert resize_mode in ["adaptive", "keep_ratio_fixed_area", "fixed_min_area", "fixed_max_area", "fixed_shape", "fixed_min_side"]

    if resize_mode == "fixed_shape":
        assert size is not None
        logger.info(f"[wan_audio] fixed_shape_resize fixed_height: {size[0]}, fixed_width: {size[1]}")
        return fixed_shape_resize(img, size[0], size[1])

    if bucket_shape is not None:
        """
        "bucket_shape": {
            "0.667": [[480, 832], [544, 960], [720, 1280]],
            "1.500": [[832, 480], [960, 544], [1280, 720]],
            "1.000": [[480, 480], [576, 576], [704, 704], [960, 960]]
        }
        """
        bucket_config = {}
        for ratio, resolutions in bucket_shape.items():
            bucket_config[float(ratio)] = np.array(resolutions, dtype=np.int64)
    else:
        bucket_config = {
            0.667: np.array([[480, 832], [544, 960], [720, 1280]], dtype=np.int64),
            1.500: np.array([[832, 480], [960, 544], [1280, 720]], dtype=np.int64),
            1.000: np.array([[480, 480], [576, 576], [704, 704], [960, 960]], dtype=np.int64),
        }

    ori_height = img.shape[-2]
    ori_weight = img.shape[-1]
    ori_ratio = ori_height / ori_weight

    if resize_mode in ("adaptive", "fixed_min_area", "fixed_max_area"):
        aspect_ratios = np.array(list(bucket_config.keys()))
        closet_aspect_idx = np.argmin(np.abs(aspect_ratios - ori_ratio))
        closet_ratio = aspect_ratios[closet_aspect_idx]

    if resize_mode == "adaptive":
        if ori_ratio < 1.0:
            target_h, target_w = 480, 832
        elif ori_ratio == 1.0:
            target_h, target_w = 480, 480
        else:
            target_h, target_w = 832, 480
        for resolution in bucket_config[closet_ratio]:
            if ori_height * ori_weight >= resolution[0] * resolution[1]:
                target_h, target_w = resolution
    elif resize_mode == "keep_ratio_fixed_area":
        if fixed_area == "480p":
            area_in_pixels = 480 * 832
        elif fixed_area == "720p":
            area_in_pixels = 720 * 1280
        elif fixed_area == "1080p":
            area_in_pixels = 1080 * 1920
        else:
            area_in_pixels = 480 * 832
        target_h = round(np.sqrt(area_in_pixels * ori_ratio))
        target_w = round(np.sqrt(area_in_pixels / ori_ratio))
    elif resize_mode == "fixed_min_area":
        target_h, target_w = bucket_config[closet_ratio][0]
    elif resize_mode == "fixed_min_side":
        if fixed_area == "1080p":
            min_side = 1080
        elif fixed_area == "720p":
            min_side = 720
        elif fixed_area == "480p":
            min_side = 480
        else:
            logger.warning(f"[wan_audio] fixed_area is not '480p', '720p' or '1080p', using default 720p: {fixed_area}")
            min_side = 720
        if ori_ratio < 1.0:
            target_h = min_side
            target_w = round(target_h / ori_ratio)
        else:
            target_w = min_side
            target_h = round(target_w * ori_ratio)
    elif resize_mode == "fixed_max_area":
        target_h, target_w = bucket_config[closet_ratio][-1]

    cropped_img = isotropic_crop_resize(img, (target_h, target_w))
    logger.info(f"[wan_audio] resize_image: {img.shape} -> {cropped_img.shape}, resize_mode: {resize_mode}, target_h: {target_h}, target_w: {target_w}")
    return cropped_img, target_h, target_w


@dataclass
class AudioSegment:
    """Data class for audio segment information"""

    audio_array: torch.Tensor
    start_frame: int
    end_frame: int


class FramePreprocessorTorchVersion:
    """Handles frame preprocessing including noise and masking"""

    def __init__(self, noise_mean: float = -3.0, noise_std: float = 0.5, mask_rate: float = 0.1):
        self.noise_mean = noise_mean
        self.noise_std = noise_std
        self.mask_rate = mask_rate

    def add_noise(self, frames: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """Add noise to frames"""

        device = frames.device
        shape = frames.shape
        bs = 1 if len(shape) == 4 else shape[0]

        # Generate sigma values on the same device
        sigma = torch.normal(mean=self.noise_mean, std=self.noise_std, size=(bs,), device=device, generator=generator)
        sigma = torch.exp(sigma)

        for _ in range(1, len(shape)):
            sigma = sigma.unsqueeze(-1)

        # Generate noise on the same device
        noise = torch.randn(*shape, device=device, generator=generator) * sigma
        return frames + noise

    def add_mask(self, frames: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """Add mask to frames"""

        device = frames.device
        h, w = frames.shape[-2:]

        # Generate mask on the same device
        mask = torch.rand(h, w, device=device, generator=generator) > self.mask_rate
        return frames * mask

    def process_prev_frames(self, frames: torch.Tensor) -> torch.Tensor:
        """Process previous frames with noise and masking"""
        frames = self.add_noise(frames, torch.Generator(device=frames.device))
        frames = self.add_mask(frames, torch.Generator(device=frames.device))
        return frames


class AudioProcessor:
    """Handles audio loading and segmentation"""

    def __init__(self, audio_sr: int = 16000, target_fps: int = 16):
        self.audio_sr = audio_sr
        self.target_fps = target_fps
        self.audio_frame_rate = audio_sr / target_fps

    def load_audio(self, audio_path: str):
        audio_array, ori_sr = load_audio_file(audio_path)
        audio_array = ta.functional.resample(audio_array.mean(0), orig_freq=ori_sr, new_freq=self.audio_sr)
        return audio_array

    def load_multi_person_audio(self, audio_paths: List[str]):
        audio_arrays = []
        max_len = 0

        for audio_path in audio_paths:
            audio_array = self.load_audio(audio_path)
            audio_arrays.append(audio_array)
            max_len = max(max_len, audio_array.numel())

        num_files = len(audio_arrays)
        padded = torch.zeros(num_files, max_len, dtype=torch.float32)

        for i, arr in enumerate(audio_arrays):
            length = arr.numel()
            padded[i, :length] = arr

        return padded

    def get_audio_range(self, start_frame: int, end_frame: int) -> Tuple[int, int]:
        """Calculate audio range for given frame range"""
        return round(start_frame * self.audio_frame_rate), round(end_frame * self.audio_frame_rate)

    def segment_audio(self, audio_array: torch.Tensor, expected_frames: int, max_num_frames: int, prev_frame_length: int = 5) -> List[AudioSegment]:
        """
        Segment audio based on frame requirements
        audio_array is (N, T) tensor
        """
        segments = []
        segments_idx = self.init_segments_idx(expected_frames, max_num_frames, prev_frame_length)

        audio_start, audio_end = self.get_audio_range(0, expected_frames)
        audio_array_ori = audio_array[:, audio_start:audio_end]

        for idx, (start_idx, end_idx) in enumerate(segments_idx):
            audio_start, audio_end = self.get_audio_range(start_idx, end_idx)
            audio_array = audio_array_ori[:, audio_start:audio_end]

            if idx < len(segments_idx) - 1:
                end_idx = segments_idx[idx + 1][0]
            else:  # for last segments
                if audio_array.shape[1] < audio_end - audio_start:
                    padding_len = audio_end - audio_start - audio_array.shape[1]
                    audio_array = F.pad(audio_array, (0, padding_len))
                    end_idx = min(end_idx, expected_frames)

            segments.append(AudioSegment(audio_array, start_idx, end_idx))
        del audio_array, audio_array_ori
        return segments

    def init_segments_idx(self, total_frame: int, clip_frame: int = 81, overlap_frame: int = 5) -> list[tuple[int, int, int]]:
        """Initialize segment indices with overlap"""
        if not 0 <= overlap_frame < clip_frame:
            raise ValueError("overlap_frame must satisfy 0 <= overlap_frame < clip_frame")
        start_end_list = []
        min_frame = clip_frame
        for start in range(0, total_frame, clip_frame - overlap_frame):
            is_last = start + clip_frame >= total_frame
            end = min(start + clip_frame, total_frame)
            if end - start < min_frame:
                end = start + min_frame
            if ((end - start) - 1) % 4 != 0:
                end = start + (((end - start) - 1) // 4) * 4 + 1
            start_end_list.append((start, end))
            if is_last:
                break
        return start_end_list


def load_image(image: Union[str, Image.Image], to_rgb: bool = True) -> Image.Image:
    _image = image
    if isinstance(image, str):
        if os.path.isfile(image):
            _image = Image.open(image)
        else:
            raise ValueError(f"Incorrect path. {image} is not a valid path.")
    # orientation transpose
    _image = ImageOps.exif_transpose(_image)
    # convert color space to sRGB
    icc_profile = _image.info.get("icc_profile")
    if icc_profile:
        srgb_profile = ImageCms.createProfile("sRGB")
        input_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc_profile))
        _image = ImageCms.profileToProfile(_image, input_profile, srgb_profile)
    # convert to "RGB"
    if to_rgb:
        _image = _image.convert("RGB")

    return _image


@RUNNER_REGISTER("seko_talk")
class WanAudioRunner(WanRunner):  # type:ignore
    input_info_state = WanAudioState
    _WARMUP_SHAPES = ((480, 480), (544, 960))
    _WARMUP_PROMPTS = (
        "A person speaks calmly.",
        "A person speaks naturally to the camera at a kitchen table. Their lips follow the supplied audio, their gaze stays mostly on the lens, and they make small movements with their hands and shoulders as the light from a nearby window falls across their face.",
    )
    _WARMUP_STEP_COUNT = 2

    def create_input_info(self, request_data):
        input_info = super().create_input_info(request_data)
        # AR images use size directly and do not expose resize-mode requests.
        if "resize_mode" in self.get_supported_request_fields(input_info.task):
            if "size" in request_data and input_info.resize_mode != "fixed_shape":
                raise ValueError("SekoTalk size requests require resize_mode=fixed_shape")
            if input_info.resize_mode == "fixed_shape":
                size = input_info.size
                if not isinstance(size, (list, tuple)) or len(size) != 2 or any(type(dim) is not int or dim <= 0 for dim in size):
                    raise ValueError("SekoTalk fixed_shape requires size with two positive integers: [height, width]")
        return input_info

    def __init__(self, config):
        super().__init__(config)
        self.name = self.config.get("name", "WanAudioRunner")
        self.task = self.config.get("task", "i2v")
        self.prev_frame_length = self.config.get("prev_frame_length", 5)
        self.video_duration = get_input_value(self.config, "video_duration", 5)
        self.frame_preprocessor = FramePreprocessorTorchVersion()

    def init_scheduler(self):
        """Initialize the audio Euler scheduler."""
        self.scheduler = EulerScheduler(self.config)

    @ProfilingContext4DebugL1("Warmup")
    def run_warmup(self):
        if self.config["model_cls"] != "seko_talk" or self.task != "rs2v":
            return super().run_warmup()

        num_frames = get_input_value(self.config, "num_frames")
        model_offload = self.config.get("cpu_offload", False) and self.config.get("offload_granularity", "block") == "model"
        for warmup_index, (height, width) in enumerate(self._WARMUP_SHAPES):
            logger.info(f"Warmup rs2v: {height}x{width}x{num_frames}, first and continuation segments")
            transformer_offloaded = not model_offload
            try:
                self._prepare_warmup_inputs(warmup_index, height, width, num_frames)
                self._run_input_encoder_local_rs2v_static()
                for is_first in (True, False):
                    # Cached VAE continuation segments emit three additional frames.
                    segment_frames = num_frames if is_first else num_frames + 3
                    self.input_info.num_frames = segment_frames
                    self.input_info.is_first = is_first
                    self.input_info.is_last = not is_first
                    self.input_info.ref_state = 0 if is_first else 1
                    self.input_info.audio_clip = torch.zeros((1, segment_frames * self.config["audio_sr"] // self.config["fps"]))
                    self.inputs = self._run_input_encoder_local_rs2v_dynamic()
                    self.scheduler.generator = None
                    self.scheduler.set_audio_adapter(self.audio_adapter)
                    self.scheduler.prepare(
                        seed=self.input_info.seed,
                        latent_shape=self.input_info.latent_shape,
                        infer_steps=self.config["infer_steps"],
                        image_encoder_output=self.inputs["image_encoder_output"],
                    )
                    torch.manual_seed(self.input_info.seed)
                    self.inputs["audio_encoder_output"] = self.encode_audio_features(self.input_info.audio_clip)
                    self.inputs["previmg_encoder_output"] = {"prev_latents": self.input_info.overlap_latent}
                    self.inputs["ref_state"] = self.input_info.ref_state
                    transformer_offloaded = not model_offload
                    for step_index in range(min(self._WARMUP_STEP_COUNT, self.scheduler.infer_steps)):
                        self.scheduler.step_pre(step_index)
                        self.model.infer(self.inputs)
                        self.scheduler.step_post()

                    latents = self.scheduler.latents
                    if model_offload:
                        self.model.to_cpu()
                        transformer_offloaded = True
                    self.run_vae_cached_decoder_withflag(latents, is_first, not is_first)
                    self.input_info.overlap_latent = latents[:, -1:].clone()
                torch_device_module.synchronize()
            finally:
                if model_offload and not transformer_offloaded:
                    with suppress(Exception):
                        self.model.to_cpu()
                self.clear_warmup_state()

        logger.info("[Warmup] Warmup completed")
        self._maybe_freeze_gc()

    def _prepare_warmup_inputs(self, warmup_index, height, width, num_frames):
        self.input_info = self.get_input_info_type("rs2v")(
            task="rs2v",
            seed=0,
            prompt=self._WARMUP_PROMPTS[warmup_index],
            image_path=Image.new("RGB", (width, height), color=0),
            size=[height, width],
            resize_mode="fixed_shape",
            num_frames=num_frames,
            audio_num=1,
            return_result_tensor=True,
        )

    def clear_warmup_state(self):
        if self.config["model_cls"] != "seko_talk" or self.task != "rs2v":
            return super().clear_warmup_state()
        self.scheduler.clear()
        self.scheduler.timesteps_ori = None
        self.scheduler.audio_adapter_t_emb = None
        self.scheduler._audio_t_emb_cache.clear()
        self.model.pre_infer.cos_sin = None
        self.model.pre_infer.rope_positions = None
        self.model.pre_infer.grid_sizes = (0, 0, 0)
        self.model.transformer_infer.cos_sin = None
        self.model.transformer_infer.rope_positions = None
        self.vae_decoder.model.clear_cache()
        self.input_info = None
        for name in ("inputs", "inputs_static", "ref_img"):
            self.__dict__.pop(name, None)
        with suppress(Exception):
            if self.audio_encoder.cpu_offload:
                self.audio_encoder.to_cpu()
            if self.audio_adapter.cpu_offload:
                self.audio_adapter.to("cpu")
            if self.vae_decoder.cpu_offload:
                self.vae_decoder.to_cpu()
        if self.config.get("cpu_offload", False) and self.config.get("offload_granularity", "block") != "model":
            self.model.transformer_infer.offload_manager.need_init_first_buffer = True
            with suppress(Exception):
                self.model.pre_weight.to_cpu()
                self.model.transformer_weights.non_block_weights_to_cpu()

    def read_audio_input(self, audio_path, spatial_size=None):
        """Read audio input - handles both single and multi-person scenarios"""
        audio_sr = self.config.get("audio_sr", 16000)
        target_fps = self.config.get("fps", 16)
        self._audio_processor = AudioProcessor(audio_sr, target_fps)

        if not isinstance(audio_path, str):
            return [], 0, None, 0

        # Get audio files from person objects or legacy format
        audio_files, mask_files = self.get_audio_files_from_audio_path(audio_path)

        # Load audio based on single or multi-person mode
        if len(audio_files) == 1:
            audio_array = self._audio_processor.load_audio(audio_files[0])
            audio_array = audio_array.unsqueeze(0)  # Add batch dimension for consistency
        else:
            audio_array = self._audio_processor.load_multi_person_audio(audio_files)

        audio_len = int(audio_array.shape[1] / audio_sr * target_fps)
        if GET_RECORDER_MODE():
            monitor_cli.lightx2v_input_audio_len.observe(audio_len)

        video_duration = self.input_info.video_duration or self.video_duration
        expected_frames = min(max(1, int(video_duration * target_fps)), audio_len)
        if expected_frames < int(video_duration * target_fps):
            logger.warning(f"Input video duration is greater than actual audio duration, using audio duration instead: audio_duration={audio_len / target_fps}, video_duration={video_duration}")

        # Segment audio (CLI / input_info wins over config_json; num_frames is not merged into config)
        num_frames = get_input_value(self.config, "num_frames", 81)
        request_frames = self.input_info.num_frames
        if request_frames is not None and request_frames > 0:
            num_frames = request_frames
        if self.config.get("model_cls") == "seko_talk_ar":
            audio_start, audio_end = self._audio_processor.get_audio_range(0, expected_frames)
            audio_segments = [AudioSegment(audio_array[:, audio_start:audio_end], 0, expected_frames)]
        else:
            audio_segments = self._audio_processor.segment_audio(audio_array, expected_frames, num_frames, self.prev_frame_length)

        # Mask latent for multi-person s2v
        if mask_files is not None:
            mask_latents = [self.process_single_mask(mask_file, spatial_size) for mask_file in mask_files]
            mask_latents = torch.cat(mask_latents, dim=0)
        else:
            mask_latents = None

        return audio_segments, expected_frames, mask_latents, len(audio_files)

    def get_audio_files_from_audio_path(self, audio_path):
        if os.path.isdir(audio_path):
            audio_files = []
            mask_files = []
            audio_config_path = os.path.join(audio_path, "config.json")
            assert os.path.exists(audio_config_path), "config.json not found in audio_path"
            with open(audio_config_path, "r") as f:
                audio_config = json.load(f)
            for talk_object in audio_config["talk_objects"]:
                audio_files.append(os.path.join(audio_path, talk_object["audio"]))
                mask_files.append(os.path.join(audio_path, talk_object["mask"]))
        else:
            audio_files = [audio_path]
            mask_files = None

        return audio_files, mask_files

    def _get_image_resize_kwargs(self):
        return {
            "resize_mode": self.input_info.resize_mode,
            "bucket_shape": self.config.get("bucket_shape", None),
            "fixed_area": self.input_info.fixed_area,
            "size": self.input_info.size or get_input_value(self.config, "size", None),
        }

    def _resolve_patched_spatial_size(self, h, w, *, align_vae_grid=False):
        patched_h = h // self.config["vae_stride"][1] // self.config["patch_size"][1]
        patched_w = w // self.config["vae_stride"][2] // self.config["patch_size"][2]
        latent_h = patched_h * self.config["patch_size"][1]
        latent_w = patched_w * self.config["patch_size"][2]
        if align_vae_grid and self.get_vae_parallel() and dist.is_initialized() and dist.get_world_size() > 1:
            latent_h, latent_w, grid_h, grid_w = self._adjust_latent_for_grid_splitting(latent_h, latent_w, dist.get_world_size())
            # Keep each axis divisible by both the VAE grid and the model patch size.
            patch_h, patch_w = self.config["patch_size"][1:]
            align_h = grid_h * patch_h // gcd(grid_h, patch_h)
            align_w = grid_w * patch_w // gcd(grid_w, patch_w)
            latent_h += -latent_h % align_h
            latent_w += -latent_w % align_w
            patched_h = latent_h // patch_h
            patched_w = latent_w // patch_w
        size = [latent_h * self.config["vae_stride"][1], latent_w * self.config["vae_stride"][2]]
        return size, patched_h, patched_w

    def process_single_mask(self, mask_file, spatial_size=None):
        mask_img = load_image(mask_file)
        mask_img = TF.to_tensor(mask_img).sub_(0.5).div_(0.5).unsqueeze(0).to(AI_DEVICE)

        if mask_img.shape[1] == 3:  # If it is an RGB three-channel image
            mask_img = mask_img[:, :1]  # Only take the first channel

        mask_img, h, w = resize_image(mask_img, **self._get_image_resize_kwargs())
        if spatial_size is None:
            size, patched_h, patched_w = self._resolve_patched_spatial_size(h, w)
        else:
            size = spatial_size
            patched_h = size[0] // self.config["vae_stride"][1] // self.config["patch_size"][1]
            patched_w = size[1] // self.config["vae_stride"][2] // self.config["patch_size"][2]
        mask_img = F.interpolate(mask_img, size=(size[0], size[1]), mode="bicubic")
        mask_latent = F.interpolate(mask_img, size=(patched_h, patched_w), mode="bicubic")
        mask_latent = (mask_latent > 0).to(torch.int8)
        return mask_latent

    def read_image_input(self, img_path):
        if isinstance(img_path, Image.Image):
            ref_img = img_path
        else:
            ref_img = load_image(img_path)
        ref_img = TF.to_tensor(ref_img).sub_(0.5).div_(0.5).unsqueeze(0).to(AI_DEVICE)

        ref_img, h, w = resize_image(ref_img, **self._get_image_resize_kwargs())
        logger.info(f"[wan_audio] resize_image target_h: {h}, target_w: {w}")
        size, patched_h, patched_w = self._resolve_patched_spatial_size(h, w, align_vae_grid=True)
        latent_h = patched_h * self.config["patch_size"][1]
        latent_w = patched_w * self.config["patch_size"][2]

        latent_shape = self.get_latent_shape_with_lat_hw(latent_h, latent_w, self.input_info.num_frames)

        logger.info(f"[wan_audio] target_h: {size[0]}, target_w: {size[1]}, latent_h: {latent_h}, latent_w: {latent_w}")

        ref_img = F.interpolate(ref_img, size=(size[0], size[1]), mode="bicubic")
        return ref_img, latent_shape, size

    @ProfilingContext4DebugL1(
        "Run Image Encoder",
        recorder_mode=GET_RECORDER_MODE(),
        metrics_func=monitor_cli.lightx2v_run_img_encode_duration,
        metrics_labels=["WanAudioRunner"],
    )
    def run_image_encoder(self, first_frame, last_frame=None):
        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            self.image_encoder = self.load_image_encoder()
        clip_encoder_out = self.image_encoder.visual([first_frame]).squeeze(0).to(GET_DTYPE()) if self.config.get("use_image_encoder", True) else None
        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            del self.image_encoder
            torch.cuda.empty_cache()
            gc.collect()
        return clip_encoder_out

    @ProfilingContext4DebugL1(
        "Run VAE Encoder",
        recorder_mode=GET_RECORDER_MODE(),
        metrics_func=monitor_cli.lightx2v_run_vae_encoder_image_duration,
        metrics_labels=["WanAudioRunner"],
    )
    def run_vae_encoder(self, img):
        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            self.vae_encoder = self.load_vae_encoder()

        img = rearrange(img, "1 C H W -> 1 C 1 H W")
        vae_encoder_out = self.vae_encoder.encode(img.to(GET_DTYPE()))

        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            del self.vae_encoder
            torch.cuda.empty_cache()
            gc.collect()
        return vae_encoder_out

    @ProfilingContext4DebugL2("Run Encoders")
    def _run_input_encoder_local_s2v(self):
        img, latent_shape, size = self.read_image_input(self.input_info.image_path)
        if self.config.get("f2v_process", False):
            self.ref_img = img
        self.input_info.latent_shape = latent_shape  # Important: set latent_shape in input_info
        clip_encoder_out = self.run_image_encoder(img) if self.config.get("use_image_encoder", True) else None
        vae_encode_out = self.run_vae_encoder(img)

        audio_segments, expected_frames, person_mask_latens, audio_num = self.read_audio_input(self.input_info.audio_path, spatial_size=size)
        # Masks have now used the same requested crop size as the image.
        # Write back the actual image size after VAE/patch alignment.
        self.input_info.size = size
        self.input_info.audio_num = audio_num
        self.input_info.with_mask = person_mask_latens is not None
        text_encoder_output = self.run_text_encoder(self.input_info)
        torch.cuda.empty_cache()
        gc.collect()
        return {
            "text_encoder_output": text_encoder_output,
            "image_encoder_output": {
                "clip_encoder_out": clip_encoder_out,
                "vae_encoder_out": vae_encode_out,
            },
            "audio_segments": audio_segments,
            "expected_frames": expected_frames,
            "person_mask_latens": person_mask_latens,
        }

    @ProfilingContext4DebugL2("Run Encoders Static (RS2V)")
    def _run_input_encoder_local_rs2v_static(self):
        img, latent_shape, size = self.read_image_input(self.input_info.image_path)
        if self.config.get("f2v_process", False):
            self.ref_img = img
        self.input_info.latent_shape = latent_shape
        self.input_info.size = size
        clip_encoder_out = self.run_image_encoder(img) if self.config.get("use_image_encoder", True) else None
        vae_encode_out = self.run_vae_encoder(img)
        text_encoder_output = self.run_text_encoder(self.input_info)

        self.inputs_static = {
            "text_encoder_output": text_encoder_output,
            "image_encoder_output": {
                "clip_encoder_out": clip_encoder_out,
                "vae_encoder_out": vae_encode_out,
            },
        }
        return self.inputs_static

    @ProfilingContext4DebugL2("Run Encoders Dynamic (RS2V)")
    def _run_input_encoder_local_rs2v_dynamic(self):
        if not hasattr(self, "inputs_static") or self.inputs_static is None:
            self._run_input_encoder_local_rs2v_static()

        inputs = self.inputs_static.copy()

        person_mask_latens = self.input_info.person_mask_latens
        if person_mask_latens is not None:
            latent_h, latent_w = self.input_info.latent_shape[-2:]
            patch_h, patch_w = self.config["patch_size"][1:]
            mask_size = (latent_h // patch_h, latent_w // patch_w)
            if person_mask_latens.shape[-2:] != mask_size:
                person_mask_latens = F.interpolate(person_mask_latens.float(), size=mask_size, mode="nearest").to(person_mask_latens.dtype)
        self.input_info.with_mask = person_mask_latens is not None
        inputs["person_mask_latens"] = person_mask_latens

        torch.cuda.empty_cache()
        gc.collect()
        return inputs

    def prepare_prev_latents(self, prev_video: Optional[torch.Tensor], prev_frame_length: int) -> Dict[str, torch.Tensor]:
        """Prepare previous latents for conditioning"""
        dtype = GET_DTYPE()
        tgt_h, tgt_w = self.input_info.size[0], self.input_info.size[1]
        num_frames = self.input_info.num_frames
        if num_frames is None or num_frames <= 0:
            num_frames = get_input_value(self.config, "num_frames")
        prev_frames = torch.zeros((1, 3, num_frames, tgt_h, tgt_w), device=AI_DEVICE)

        if prev_video is not None:
            # Extract and process last frames
            last_frames = prev_video[:, :, -prev_frame_length:].to(AI_DEVICE)
            if not self.config.get("f2v_process", False):
                last_frames = self.frame_preprocessor.process_prev_frames(last_frames)
            prev_frames[:, :, :prev_frame_length] = last_frames
            prev_len = (prev_frame_length - 1) // 4 + 1
        else:
            prev_len = 0

        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            self.vae_encoder = self.load_vae_encoder()

        _, nframe, height, width = self.model.scheduler.latents.shape
        with ProfilingContext4DebugL1(
            "vae_encoder in init run segment",
            recorder_mode=GET_RECORDER_MODE(),
            metrics_func=monitor_cli.lightx2v_run_vae_encoder_pre_latent_duration,
            metrics_labels=["WanAudioRunner"],
        ):
            prev_latents = self.vae_encoder.encode(prev_frames.to(dtype))

            prev_mask = torch.zeros((4, nframe, height, width), device=AI_DEVICE, dtype=dtype)
            prev_mask[:, : max(prev_len, 0)] = 1

        if prev_latents.shape[-2:] != (height, width):
            logger.warning(f"Size mismatch: prev_latents {prev_latents.shape} vs scheduler latents (H={height}, W={width}). Config tgt_h={tgt_h}, tgt_w={tgt_w}")
            prev_latents = torch.nn.functional.interpolate(prev_latents, size=(height, width), mode="bilinear", align_corners=False)

        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            del self.vae_encoder
            torch.cuda.empty_cache()
            gc.collect()

        return {"prev_latents": prev_latents, "prev_mask": prev_mask}

    def encode_audio_features(self, audio_array):
        features_list = []
        for i in range(audio_array.shape[0]):
            feat = self.audio_encoder.infer(audio_array[i])
            feat = self.audio_adapter.forward_audio_proj(feat, self.model.scheduler.latents.shape[1])
            features_list.append(feat.squeeze(0))
        return torch.stack(features_list, dim=0)

    def get_video_segment_num(self):
        self.video_segment_num = len(self.inputs["audio_segments"])

    def _init_result_tensors(self, num_frames):
        height, width = self.va_controller.record_h, self.va_controller.record_w
        self.gen_video_final = torch.zeros((num_frames, height, width, 3), dtype=torch.float32, device="cpu")
        _, audio_end = self._audio_processor.get_audio_range(0, num_frames)
        self.cut_audio_final = torch.zeros(audio_end, dtype=torch.float32, device="cpu")

    def init_run(self):
        super().init_run()
        self.scheduler.set_audio_adapter(self.audio_adapter)
        if self.config.get("f2v_process", False):
            self.prev_video = self.ref_img.unsqueeze(2)
        else:
            self.prev_video = None
        self.cut_audio_final = None
        if self.input_info.return_result_tensor and self.va_controller.reader is None:
            self._init_result_tensors(self.inputs["expected_frames"])

    @ProfilingContext4DebugL1(
        "Init run segment",
        recorder_mode=GET_RECORDER_MODE(),
        metrics_func=monitor_cli.lightx2v_run_init_run_segment_duration,
        metrics_labels=["WanAudioRunner"],
    )
    def init_run_segment(self, segment_idx, audio_array=None):
        self.segment_idx = segment_idx
        if audio_array is not None:
            end_idx = round(audio_array.shape[0] / self._audio_processor.audio_frame_rate) - self.prev_frame_length
            audio_tensor = torch.Tensor(audio_array).float().unsqueeze(0)
            self.segment = AudioSegment(audio_tensor, 0, end_idx)
        else:
            self.segment = self.inputs["audio_segments"][segment_idx]

        self.input_info.seed = self.input_info.seed + segment_idx
        torch.manual_seed(self.input_info.seed)
        # logger.info(f"Processing segment {segment_idx + 1}/{self.video_segment_num}, seed: {self.config.seed}")

        if (self.config.get("lazy_load", False) or self.config.get("unload_modules", False)) and not hasattr(self, "audio_encoder"):
            self.audio_encoder = self.load_audio_encoder()

        self.inputs["audio_encoder_output"] = self.encode_audio_features(self.segment.audio_array)
        self.inputs["previmg_encoder_output"] = self.prepare_prev_latents(self.prev_video, prev_frame_length=self.prev_frame_length)

        # Reset scheduler for non-first segments
        if segment_idx > 0:
            self.model.scheduler.reset(self.input_info.seed, self.input_info.latent_shape)

    @ProfilingContext4DebugL1(
        "End run segment",
        recorder_mode=GET_RECORDER_MODE(),
        metrics_func=monitor_cli.lightx2v_run_end_run_segment_duration,
        metrics_labels=["WanAudioRunner"],
    )
    def end_run_segment(self, segment_idx, valid_duration=1e9):
        # The final fixed-audio segment is checked together with recorder shutdown.
        check_segment = self.va_controller.reader is None and self.va_controller.output_video_path and segment_idx + 1 < self.video_segment_num
        with sync_rank_errors("Audio/video segment") if check_segment else nullcontext():
            self.gen_video = self.publish_video_segment(segment_idx, self.gen_video, self.segment, valid_duration)
        self.prev_video = self.gen_video

    def publish_video_segment(self, segment_idx, video, segment, valid_duration):
        video = torch.clamp(video, -1, 1).to(torch.float)
        useful_length = segment.end_frame - segment.start_frame
        controller = self.va_controller
        recorder = controller.recorder
        gen_video = video[:, :, :useful_length]
        # The live buffer reuses raw frames after a voice switch. Display normalization is in-place.
        keep_reference = controller.reader is not None and recorder is not None and recorder.realtime and not controller.is_seko_talk_ar
        video_seg = gen_video.to("cpu", copy=keep_reference)
        audio_start, audio_end = self._audio_processor.get_audio_range(segment.start_frame, segment.end_frame)
        audio_seg = segment.audio_array[:, : audio_end - audio_start]
        audio_seg = audio_seg.sum(dim=0)  # Multiple audio tracks, mixed into one track
        video_seg = wan_vae_to_comfy(video_seg)

        if "video_super_resolution" in self.config and self.vsr_model is not None:
            # logger.info(f"Applying video super resolution with scale {self.config['video_super_resolution']['scale']}")
            video_seg = self.vsr_model.super_resolve_frames(
                video_seg,
                seed=self.config["video_super_resolution"]["seed"],
                scale=self.config["video_super_resolution"]["scale"],
            )

        if recorder is not None:
            if controller.is_seko_talk_ar:
                gen_video = torch.full((1, 1, useful_length), int(segment_idx), dtype=torch.int64, device=AI_DEVICE)
            controller.pub_livestream(video_seg, audio_seg, gen_video, valid_duration=valid_duration)
        if self.gen_video_final is not None:
            self.gen_video_final[segment.start_frame : segment.end_frame].copy_(video_seg)
            self.cut_audio_final[audio_start:audio_end].copy_(audio_seg)

        del video_seg, audio_seg
        self.maybe_empty_cache()
        return video

    @ProfilingContext4DebugL1(
        "End run segment stream",
        recorder_mode=GET_RECORDER_MODE(),
        metrics_func=monitor_cli.lightx2v_run_end_run_segment_duration,
        metrics_labels=["WanAudioRunner"],
    )
    def end_run_segment_stream(self, latents, valid_duration=1e9):
        valid_length = self.segment.end_frame - self.segment.start_frame
        frame_segments = []
        frame_idx = 0
        segment_audio_start, _ = self._audio_processor.get_audio_range(self.segment.start_frame, self.segment.end_frame)

        # frame_segment: 1*C*1*H*W, 1*C*4*H*W, 1*C*4*H*W, ...
        for origin_seg in self.run_vae_decoder_stream(latents):
            origin_seg = torch.clamp(origin_seg, -1, 1).to(torch.float)
            valid_T = min(valid_length - frame_idx, origin_seg.shape[2])

            video_seg = wan_vae_to_comfy(origin_seg[:, :, :valid_T].cpu())
            audio_start, audio_end = self._audio_processor.get_audio_range(self.segment.start_frame + frame_idx, self.segment.start_frame + frame_idx + valid_T)
            audio_seg = self.segment.audio_array[:, audio_start - segment_audio_start : audio_end - segment_audio_start].sum(dim=0)

            if self.va_controller.recorder is not None:
                self.va_controller.pub_livestream(video_seg, audio_seg, origin_seg[:, :, :valid_T], valid_duration=valid_duration)

            frame_segments.append(origin_seg)
            frame_idx += valid_T
            cur_duration = valid_T / self.config.get("fps", 16)
            valid_duration = max(valid_duration - cur_duration, 0)
            del video_seg, audio_seg

        # Update prev_video for next iteration
        self.prev_video = torch.cat(frame_segments, dim=2)
        torch.cuda.empty_cache()

    def _init_va_controller(self):
        with sync_rank_errors("Audio/video startup"):
            self.va_controller = VAController(self)
            logger.info(f"init va_recorder: {self.va_controller.recorder} and va_reader: {self.va_controller.reader}")
            if self.va_controller.reader is not None:
                self.va_controller.start()

    def run_main(self):
        try:
            self.va_controller = None
            self._init_va_controller()

            # fixed audio segments inputs
            if self.va_controller.reader is None:
                with sync_rank_errors("Audio/video recording") if self.va_controller.output_video_path else nullcontext():
                    result = super().run_main()
                    controller, self.va_controller = self.va_controller, None
                    controller.clear()
                    return result

            self.init_run()
            # steam audio input, video segment num is unlimited
            self.video_segment_num = 1000000
            segment_idx = 0
            fail_count, max_fail_count = 0, 10
            self.va_controller.before_control()

            while True:
                with ProfilingContext4DebugL1(f"stream segment get audio segment {segment_idx}"):
                    control = self.va_controller.next_control()
                    if control.action == "blank_to_voice":
                        self.prev_video = control.data
                    elif control.action == "switch_image":
                        self.input_info.image_path = control.data
                        self.inputs = self.run_input_encoder()
                        if self.config.get("f2v_process", False):
                            self.prev_video = self.ref_img.unsqueeze(2)
                        else:
                            self.prev_video = None
                    elif control.action == "wait":
                        time.sleep(0.01)
                        continue

                    audio_array, valid_duration = self.va_controller.reader.get_audio_segment()
                    if audio_array is None:
                        fail_count += 1
                        logger.warning(f"Failed to get audio chunk {fail_count} times")
                        if fail_count > max_fail_count:
                            raise Exception(f"Failed to get audio chunk {fail_count} times, stop reader")
                        continue

                with ProfilingContext4DebugL1(f"stream segment end2end {segment_idx}"):
                    try:
                        # reset pause signal
                        self.pause_signal = False
                        self.can_pause = valid_duration <= 1e-5
                        self.init_run_segment(segment_idx, audio_array)
                        self.check_stop()
                        latents = self.run_segment(segment_idx)
                        self.check_stop()
                        if self.config.get("use_stream_vae", False):
                            self.end_run_segment_stream(latents, valid_duration=valid_duration)
                        else:
                            self.gen_video = self.run_vae_decoder(latents)
                            self.check_stop()
                            self.end_run_segment(segment_idx, valid_duration=valid_duration)
                        segment_idx += 1
                        fail_count = 0
                    except Exception as e:
                        if "pause_signal, pause running" in str(e):
                            logger.warning(f"model infer audio pause: {e}, should continue")
                        else:
                            raise
        finally:
            if self.va_controller is not None:
                controller, self.va_controller = self.va_controller, None
                controller.clear(success=False)
            if hasattr(self.model, "inputs"):
                self.end_run()

    @ProfilingContext4DebugL1("Process after vae decoder")
    def process_images_after_vae_decoder(self):
        if self.input_info.return_result_tensor:
            audio_waveform = self.cut_audio_final.unsqueeze(0).unsqueeze(0)
            comfyui_audio = {"waveform": audio_waveform, "sample_rate": self._audio_processor.audio_sr}
            return {"video": self.gen_video_final, "audio": comfyui_audio}
        return {"video": None, "audio": None}

    def load_transformer(self):
        wan_model_kwargs = {"model_path": self.config["model_path"], "config": self.config, "device": self.init_device}
        lora_configs = self.config.get("lora_configs")
        if not lora_configs:
            model = WanAudioModel(**wan_model_kwargs)
        else:
            model = build_wan_model_with_lora(WanAudioModel, self.config, wan_model_kwargs, lora_configs, model_type="wan2.1")
        return model

    def load_audio_encoder(self):
        audio_encoder_path = self.config.get("audio_encoder_path", os.path.join(self.config["model_path"], "TencentGameMate-chinese-hubert-large"))
        audio_encoder_offload = self.config.get("audio_encoder_cpu_offload", self.config.get("cpu_offload", False))
        dummy_model = self.config.get("dummy_model", False)
        model = SekoAudioEncoderModel(audio_encoder_path, self.config["audio_sr"], audio_encoder_offload, dummy_model=dummy_model)
        return model

    def load_audio_adapter(self):
        audio_adapter_offload = self.config.get("audio_adapter_cpu_offload", self.config.get("cpu_offload", False))
        if audio_adapter_offload:
            device = torch.device("cpu")
        else:
            device = torch.device(AI_DEVICE)
        audio_adapter = AudioAdapter(
            attention_head_dim=self.config["dim"] // self.config["num_heads"],
            num_attention_heads=self.config["num_heads"],
            base_num_layers=self.config["num_layers"],
            interval=1,
            audio_feature_dim=1024,
            time_freq_dim=256,
            projection_transformer_layers=4,
            mlp_dims=(1024, 1024, 32 * 1024),
            quantized=self.config.get("adapter_quantized", False),
            quant_scheme=self.config.get("adapter_quant_scheme", None),
            cpu_offload=audio_adapter_offload,
        )

        audio_adapter.to(device)
        if not self.config.get("dummy_model", False):
            weights_dict = load_weights(self.config["adapter_model_path"], cpu_offload=audio_adapter_offload, remove_key="ca", load_from_rank0=False)
            audio_adapter.load_state_dict(weights_dict, strict=False)
        else:
            logger.info("[DummyModel] Skipping audio adapter weight loading, using random init")
        return audio_adapter.to(dtype=GET_DTYPE())

    def load_model(self):
        super().load_model()
        with ProfilingContext4DebugL2("Load audio encoder and adapter"):
            self.audio_encoder = self.load_audio_encoder()
            self.audio_adapter = self.load_audio_adapter()

    def get_latent_shape_with_lat_hw(self, latent_h, latent_w, num_frames=None):
        num_frames = num_frames if num_frames is not None and num_frames > 0 else get_input_value(self.config, "num_frames")
        latent_shape = [
            self.config.get("num_channels_latents", 16),
            (num_frames - 1) // self.config["vae_stride"][0] + 1,
            latent_h,
            latent_w,
        ]
        return latent_shape

    @ProfilingContext4DebugL1("Run VAE Decoder")
    def run_vae_cached_decoder_withflag(self, latents, is_first: bool, is_last: bool):
        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            self.vae_decoder = self.load_vae_decoder()
        images = self.vae_decoder.cached_decode_withflag(latents.to(GET_DTYPE()), is_first, is_last)
        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            del self.vae_decoder
            torch.cuda.empty_cache()
            gc.collect()
        return images

    def run_clip(self):
        infer_steps = self.model.scheduler.infer_steps
        for step_index in range(infer_steps):
            logger.info(f"==> step_index: {step_index + 1} / {infer_steps}")
            with ProfilingContext4DebugL1("step_pre"):
                self.model.scheduler.step_pre(step_index=step_index)
            with ProfilingContext4DebugL1("🚀 infer_main"):
                self.model.infer(self.inputs)
            with ProfilingContext4DebugL1("step_post"):
                self.model.scheduler.step_post()

        return self.model.scheduler.latents

    def run_clip_main(self):
        self.scheduler.set_audio_adapter(self.audio_adapter)

        if self.config["model_cls"] == "seko_talk" and self.task == "rs2v":
            # Each segment's seed controls its initial noise.
            self.model.scheduler.generator = None
        self.model.scheduler.prepare(
            seed=self.input_info.seed, latent_shape=self.input_info.latent_shape, infer_steps=self.config["infer_steps"], image_encoder_output=self.inputs["image_encoder_output"]
        )

        torch.manual_seed(self.input_info.seed)

        if self.config.get("f2v_process", False):
            if self.input_info.overlap_frame is None:
                self.input_info.overlap_frame = self.ref_img.unsqueeze(2)

        # 处理音频输入
        audio_clip = self.input_info.audio_clip
        self.inputs["audio_encoder_output"] = self.encode_audio_features(audio_clip)
        # 处理前一帧图像或latent输入
        if self.task in ["rs2v"]:
            self.inputs["previmg_encoder_output"] = {"prev_latents": self.input_info.overlap_latent}
            self.inputs["ref_state"] = self.input_info.ref_state
        else:
            self.inputs["previmg_encoder_output"] = self.prepare_prev_latents(self.input_info.overlap_frame, prev_frame_length=self.prev_frame_length)
        # 执行dit推理
        latents = self.run_clip()
        # 运行vae decoder
        if self.task in ["rs2v"]:
            gen_video = self.run_vae_cached_decoder_withflag(latents, self.input_info.is_first, self.input_info.is_last)
        else:
            gen_video = self.run_vae_decoder(latents)

        return gen_video, audio_clip, latents

    def run_clip_pipeline(self, input_info):
        self.input_info = input_info
        self.inputs = self.run_input_encoder()
        return self.run_clip_main()


@RUNNER_REGISTER("seko_talk_ar")
class WanAudioARRunner(AutoregressiveRunnerMixin, WanStreamingVAERunnerMixin, WanAudioRunner):
    _WARMUP_SHAPES = ()
    _WARMUP_PROMPTS = ("A person speaks calmly to the camera.",)

    def prepare_request(self, request_data):
        input_info = super().prepare_request(request_data)
        if self.config.get("prompt_travel") and request_data.get("prompt") is not None:
            raise ValueError("SekoTalk AR prompt cannot be overridden while prompt_travel is configured; edit prompt_travel_text or remove prompt_travel to use a single prompt.")
        return input_info

    def get_stream_output_path(self, input_info):
        # Live audio uses VAController's editable publication buffer for
        # interrupt/rollback. Fixed audio uses the common append-only writer.
        if isinstance(input_info.audio_path, dict):
            return None
        return super().get_stream_output_path(input_info)

    def validate_warmup(self):
        if self.config.get("lazy_load", False):
            raise NotImplementedError("Seko AR warmup requires loaded model weights")

    def _run_warmup(self):
        self.scheduler.set_audio_adapter(self.audio_adapter)
        ar = self.config["ar_config"]
        chunk_frames = ar["num_frame_per_chunk"]
        if "hybrid_attn" in ar:
            visible_frames = ar["sink_size"] + max(int(window[1:]) for window in ar["hybrid_attn"].split("-")) * chunk_frames
        else:
            visible_frames = ar.get("local_attn_size", 21)
        chunks = (visible_frames + chunk_frames - 1) // chunk_frames + 1
        for warmup_index, (height, width) in enumerate(self.get_warmup_resolutions()):
            latent_shape = self.get_warmup_latent_shape(height, width)
            latent_shape[1] = chunks * chunk_frames
            self._prepare_warmup_inputs(warmup_index, height, width, latent_shape)
            self.scheduler.prepare(seed=0, latent_shape=latent_shape, infer_steps=self.config["infer_steps"])
            self.get_video_segment_num()
            self.init_kv_cache_manager()
            self.prefill_reference_kv()
            logger.info("[Warmup] Seko AR {}x{}, {} chunks", height, width, chunks)
            for chunk in range(chunks):
                latents = self.run_segment(chunk)
                self.decode_segment_latents(chunk, latents)
            torch.cuda.synchronize()
            self.clear_warmup_state()

    def _prepare_warmup_inputs(self, warmup_index, height, width, latent_shape):
        prompt = self._WARMUP_PROMPTS[warmup_index]
        text_output = self.run_text_encoder(self.get_input_info_type("rs2v")(task="rs2v", prompt=prompt))
        self.input_info = self.get_input_info_type("rs2v")(task="rs2v", prompt=prompt, seed=0, size=[height, width])
        self.input_info.latent_shape = latent_shape
        reference = torch.zeros(1, 3, height, width, device=AI_DEVICE)
        self.inputs = {
            "text_encoder_output": text_output,
            "image_encoder_output": {"clip_encoder_out": self.run_image_encoder(reference), "vae_encoder_out": self.run_vae_encoder(reference)},
            "audio_encoder_output": torch.zeros(1, latent_shape[1], self.config["audio_num_tokens"], self.config["audio_projection_dim"], device=AI_DEVICE, dtype=GET_DTYPE()),
            "person_mask_latens": None,
            "ref_state": self.config.get("ref_state", 0),
        }

    def clear_warmup_state(self):
        super().clear_warmup_state()
        self.reset_model_request_state()
        self.model.transformer_infer.reset_kv_cache()
        self.input_info = None
        self.inputs = {}

    @dataclass(frozen=True)
    class PromptTravelSegment:
        start_frame: int
        text: str
        start_latent: int

    def __init__(self, config):
        super().__init__(config)
        self.prompt_travel_segments = None
        self.prompt_travel_text_encoder_outputs = None
        self._voice_text_encoder_output = None
        self._silence_text_encoder_output = None
        self._voice_prompt_text = None
        self._silence_prompt_text = None
        self.audio_sliding_processor = CausalAudioSlidingProcessor(
            audio_window=self.config.get("audio_window", 1.0),
            look_ahead=self.config.get("look_ahead", 0.0),
            audio_feat_window_neighbor_frame=self.config.get("audio_feat_window_neighbor_frame", 0),
            video_fps=self.config.get("fps", 16),
            audio_sr=self.config.get("audio_sr", 16000),
            audio_feat_fps=self.config.get("audio_feat_fps", 50),
        )

    def run_text_encoder(self, input_info):
        """Retain small static prompt embeddings across audio requests."""
        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            return super().run_text_encoder(input_info)
        cache = getattr(self, "_ar_text_conditions", None)
        if cache is None:
            cache = self._ar_text_conditions = {}
        key = (input_info.prompt, getattr(input_info, "negative_prompt", None), tuple(id(encoder) for encoder in self.text_encoders))
        if key not in cache:
            if len(cache) == 4:
                cache.pop(next(iter(cache)))
            cache[key] = super().run_text_encoder(input_info)
        return cache[key]

    def _reference_condition_key(self):
        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            return None
        image = self.input_info.image_path
        if isinstance(image, (str, os.PathLike)):
            path = os.path.realpath(image)
            stat = os.stat(path)
            identity = path, stat.st_mtime_ns, stat.st_size
        elif isinstance(image, Image.Image):
            identity = image.mode, image.size, hashlib.sha256(image.tobytes()).hexdigest()
        else:
            return None
        return (identity, tuple(self.input_info.size or get_input_value(self.config, "size")), id(self.image_encoder), id(self.vae_encoder), self.config.get("use_image_encoder", True))

    def _prepare_reference_condition(self):
        key = self._reference_condition_key()
        cached = getattr(self, "_ar_reference_condition", None)
        if key is not None and cached is not None and cached[0] == key:
            _, clip, vae, latent_shape, size = cached
            return clip, vae, list(latent_shape), list(size)
        image, latent_shape, size = self.read_image_input(self.input_info.image_path)
        clip = self.run_image_encoder(image) if self.config.get("use_image_encoder", True) else None
        vae = self.run_vae_encoder(image)
        self._ar_reference_condition = (key, clip, vae, tuple(latent_shape), tuple(size)) if key is not None else None
        return clip, vae, latent_shape, size

    def init_scheduler(self):
        self.scheduler = WanAudioARScheduler(self.config)

    def load_transformer(self):
        wan_model_kwargs = {"model_path": self.config["model_path"], "config": self.config, "device": self.init_device}
        lora_configs = self.config.get("lora_configs")
        if not lora_configs:
            model = WanAudioARModel(**wan_model_kwargs)
        else:
            model = build_wan_model_with_lora(WanAudioARModel, self.config, wan_model_kwargs, lora_configs, model_type="wan2.1")
        return model

    def load_audio_adapter(self):
        audio_adapter_offload = self.config.get("audio_adapter_cpu_offload", self.config.get("cpu_offload", False))
        device = torch.device("cpu") if audio_adapter_offload else torch.device(AI_DEVICE)
        self.config.setdefault("audio_num_tokens", self.config.get("num_audio_tokens", 32))
        projection_dim = self.config.get("audio_projection_dim", self.config.get("audio_feature_dim", 1024))
        audio_adapter = AudioAdapter(
            attention_head_dim=self.config["dim"] // self.config["num_heads"],
            num_attention_heads=self.config["num_heads"],
            base_num_layers=self.config["num_layers"],
            interval=1,
            audio_feature_dim=self.config.get("audio_feature_dim", 1024),
            num_tokens=self.config["audio_num_tokens"],
            time_freq_dim=256,
            projection_transformer_layers=self.config.get("projection_transformer_layers", 4),
            mlp_dims=(1024, 1024, self.config["audio_num_tokens"] * projection_dim),
            quantized=self.config.get("adapter_quantized", False),
            quant_scheme=self.config.get("adapter_quant_scheme", None),
            cpu_offload=audio_adapter_offload,
            causal_projection=True,
            projection_dim=projection_dim,
        )
        audio_adapter.to(device)
        if not self.config.get("dummy_model", False):
            weights_dict = load_weights(self.config["adapter_model_path"], cpu_offload=audio_adapter_offload, remove_key="ca", load_from_rank0=False)
            audio_adapter.load_state_dict(weights_dict, strict=False)
        else:
            logger.info("[DummyModel] Skipping causal audio adapter weight loading, using random init")
        return audio_adapter.to(dtype=GET_DTYPE())

    def read_image_input(self, img_path):
        if isinstance(img_path, Image.Image):
            ref_img = img_path
        else:
            ref_img = load_image(img_path)

        input_size = self.input_info.size
        target_h, target_w = get_input_value(self.config, "size", (480, 832))
        if input_size is not None and len(input_size) >= 2:
            target_h = input_size[0] or target_h
            target_w = input_size[1] or target_w
        target_h, target_w = int(target_h), int(target_w)
        size = [target_h, target_w]

        ref_img = torch.from_numpy(np.array(ref_img))
        if ref_img.ndim == 2:
            ref_img = ref_img.unsqueeze(-1).expand(-1, -1, 3)
        ref_img = rearrange(ref_img[..., :3], "H W C -> 1 C H W").contiguous().to(AI_DEVICE)
        ref_img = isotropic_crop_resize(ref_img, (target_h, target_w))
        ref_img = (ref_img - 127.5) / 127.5

        latent_h = target_h // self.config["vae_stride"][1]
        latent_w = target_w // self.config["vae_stride"][2]
        num_frames = self.input_info.num_frames
        if num_frames is not None and num_frames > 0:
            latent_shape = self.get_latent_shape_with_lat_hw(latent_h, latent_w, num_frames)
        else:
            latent_shape = self.get_latent_shape_with_lat_hw(latent_h, latent_w)

        logger.info(f"[wan_audio_ar] image resize target_h: {target_h}, target_w: {target_w}, latent_h: {latent_h}, latent_w: {latent_w}")
        return ref_img, latent_shape, size

    def _parse_prompt_travel_segments(self):
        prompt_travel = self.config.get("prompt_travel")
        if not isinstance(prompt_travel, dict):
            raise ValueError("prompt_travel config must be a dict")
        texts = prompt_travel.get("prompt_travel_text")
        starts = prompt_travel.get("prompt_travel_start_frames")
        if not isinstance(texts, list) or not isinstance(starts, list):
            raise ValueError("Prompt travel requires prompt_travel_text and prompt_travel_start_frames lists")
        if len(texts) != len(starts):
            raise ValueError("prompt_travel_text and prompt_travel_start_frames must have the same length")
        if not texts:
            raise ValueError("Prompt travel requires at least one segment")

        t_compress = int(self.config["vae_stride"][0])
        segments = []
        prev_start_frame = None
        for idx, (text, start_frame) in enumerate(zip(texts, starts)):
            if not isinstance(text, str) or text == "":
                raise ValueError("each prompt travel segment requires non-empty text")
            if not isinstance(start_frame, int) or start_frame < 0:
                raise ValueError("each prompt travel segment requires a non-negative integer start_frame")
            if idx > 0 and start_frame <= prev_start_frame:
                raise ValueError("prompt_travel_start_frames must be strictly increasing")
            start_latent = start_frame // t_compress
            segments.append(self.PromptTravelSegment(start_frame=start_frame, text=text, start_latent=start_latent))
            prev_start_frame = start_frame

        if segments[0].start_frame != 0:
            raise ValueError("the first prompt travel segment must start at frame 0")
        return segments

    @staticmethod
    def _select_prompt_travel_index(segments, latent_idx):
        selected = 0
        for idx, segment in enumerate(segments):
            if latent_idx < segment.start_latent:
                break
            selected = idx
        return selected

    def _pad_text_encoder_outputs(self, contexts):
        return torch.stack([torch.cat([u, u.new_zeros(self.config["text_len"] - u.size(0), u.size(1))]) for u in contexts])

    def _infer_texts_one_by_one(self, texts):
        padded_contexts = []
        for text in texts:
            padded_contexts.append(self._pad_text_encoder_outputs(self.text_encoders[0].infer([text]))[0])
        return torch.stack(padded_contexts)

    def _encode_prompt_travel_segments(self, input_info):
        segments = self._parse_prompt_travel_segments()
        prompts = [segment.text for segment in segments]
        start_latents = torch.tensor([segment.start_latent for segment in segments], dtype=torch.long)

        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            self.text_encoders = self.load_text_encoder()

        if GET_RECORDER_MODE():
            for prompt in prompts:
                monitor_cli.lightx2v_input_prompt_len.observe(len(prompt))

        neg_prompt = input_info.negative_prompt
        if self.config.get("enable_cfg", False) and self.config.get("cfg_parallel", False):
            cfg_p_group = self.config["device_mesh"].get_group(mesh_dim="cfg_p")
            cfg_p_rank = dist.get_rank(cfg_p_group)
            if cfg_p_rank == 0:
                context = self._infer_texts_one_by_one(prompts)
                encoded = [{"context": context[idx : idx + 1]} for idx in range(len(segments))]
            else:
                context_null = self._pad_text_encoder_outputs(self.text_encoders[0].infer([neg_prompt]))
                encoded = [{"context_null": context_null} for _ in segments]
        else:
            context = self._infer_texts_one_by_one(prompts)
            context_null = None
            if self.config.get("enable_cfg", False):
                context_null = self._pad_text_encoder_outputs(self.text_encoders[0].infer([neg_prompt]))
            encoded = [{"context": context[idx : idx + 1], "context_null": context_null} for idx in range(len(segments))]

        for idx, text_encoder_output in enumerate(encoded):
            text_encoder_output["prompt_travel_start_latents"] = start_latents
            text_encoder_output["prompt_travel_index"] = idx

        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            del self.text_encoders[0]
            torch_device_module.empty_cache()
            gc.collect()

        logger.info(f"Prompt travel enabled with {len(segments)} prompt segments, start_latents={start_latents.tolist()}")
        return segments, encoded

    def _prepare_prompt_travel(self, input_info):
        self.prompt_travel_segments = None
        self.prompt_travel_text_encoder_outputs = None
        if not self.config.get("prompt_travel"):
            return
        self.prompt_travel_segments, self.prompt_travel_text_encoder_outputs = self._encode_prompt_travel_segments(input_info)

    def _apply_prompt_travel_for_latent(self, latent_idx):
        if not self.prompt_travel_text_encoder_outputs:
            return
        latent_idx = int(latent_idx)
        prompt_idx = self._select_prompt_travel_index(self.prompt_travel_segments, latent_idx)
        self.inputs["text_encoder_output"] = self.prompt_travel_text_encoder_outputs[prompt_idx]
        self.input_info.prompt = self.prompt_travel_segments[prompt_idx].text
        logger.info(
            f"Prompt travel latent={latent_idx}: applying segment {prompt_idx}, "
            f"start_frame={self.prompt_travel_segments[prompt_idx].start_frame}, "
            f"start_latent={self.prompt_travel_segments[prompt_idx].start_latent}"
        )

    def _prepare_silence_voice_prompts(self, voice_text_encoder_output):
        """Optional stream mode: voice uses input_info.prompt, silence uses config silence_prompt."""
        self._voice_text_encoder_output = None
        self._silence_text_encoder_output = None
        self._voice_prompt_text = None
        self._silence_prompt_text = None
        silence_prompt = self.config.get("silence_prompt")
        if not isinstance(silence_prompt, str) or not silence_prompt.strip():
            return
        self._voice_text_encoder_output = voice_text_encoder_output
        self._voice_prompt_text = self.input_info.prompt
        orig_prompt = self.input_info.prompt
        self.input_info.prompt = silence_prompt
        self._silence_text_encoder_output = self.run_text_encoder(self.input_info)
        self.input_info.prompt = orig_prompt
        self._silence_prompt_text = silence_prompt
        logger.info(f"prompt: {orig_prompt}, silence_prompt: {silence_prompt}")

    def _apply_silence_voice_prompt(self, is_silence):
        if self._silence_text_encoder_output is None or self._voice_text_encoder_output is None:
            return False
        if is_silence:
            self.inputs["text_encoder_output"] = self._silence_text_encoder_output
            self.input_info.prompt = self._silence_prompt_text
        else:
            self.inputs["text_encoder_output"] = self._voice_text_encoder_output
            self.input_info.prompt = self._voice_prompt_text
        return True

    def _validate_prompt_travel_schedule(self, allow_open_ended=False):
        if not self.prompt_travel_segments:
            return
        latent_length = int(self.input_info.latent_shape[1])
        if self.prompt_travel_segments[0].start_latent != 0:
            raise ValueError("invalid prompt travel schedule: the first start_latent must be 0")
        prev_start_latent = -1
        for segment in self.prompt_travel_segments:
            if segment.start_latent < prev_start_latent:
                raise ValueError("invalid prompt travel schedule: start_latents must be non-decreasing")
            if segment.start_latent == prev_start_latent:
                logger.warning(f"Prompt travel segment at frame {segment.start_frame} maps to duplicate latent {segment.start_latent}; the later segment will be selected at that latent.")
            if not allow_open_ended and segment.start_latent >= latent_length:
                raise ValueError(f"prompt travel start_frame {segment.start_frame} is outside latent length {latent_length}")
            prev_start_latent = segment.start_latent

    @ProfilingContext4DebugL2("Run Encoders")
    def _run_input_encoder_local_s2v(self):
        if self.config.get("f2v_process", False):
            # This mode needs the original RGB tensor as well as its features.
            img, latent_shape, size = self.read_image_input(self.input_info.image_path)
            self.ref_img = img
            clip_encoder_out = self.run_image_encoder(img) if self.config.get("use_image_encoder", True) else None
            vae_encode_out = self.run_vae_encoder(img)
        else:
            clip_encoder_out, vae_encode_out, latent_shape, size = self._prepare_reference_condition()
        self.input_info.latent_shape = latent_shape

        audio_segments, expected_frames, person_mask_latens, audio_num = self.read_audio_input(self.input_info.audio_path)
        self.input_info.size = size
        self.input_info.audio_num = audio_num
        self.input_info.with_mask = person_mask_latens is not None

        if self.config.get("prompt_travel"):
            self._prepare_prompt_travel(self.input_info)
            text_encoder_output = self.prompt_travel_text_encoder_outputs[0]
            self.input_info.prompt = self.prompt_travel_segments[0].text
        else:
            text_encoder_output = self.run_text_encoder(self.input_info)
            self._prepare_silence_voice_prompts(text_encoder_output)

        torch.cuda.empty_cache()
        gc.collect()
        return {
            "text_encoder_output": text_encoder_output,
            "image_encoder_output": {
                "clip_encoder_out": clip_encoder_out,
                "vae_encoder_out": vae_encode_out,
            },
            "audio_segments": audio_segments,
            "expected_frames": expected_frames,
            "person_mask_latens": person_mask_latens,
        }

    def init_run(self):
        self.gen_video_final = None
        self.cut_audio_final = None
        # A new AR request never consumes the preceding published video.
        # Retaining it here can keep an entire FP32 GPU clip alive.
        self.gen_video = None
        self.prev_video = None
        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            self.model = self.load_transformer()
            self.model.set_scheduler(self.scheduler)
        self.scheduler.set_audio_adapter(self.audio_adapter)

    def get_video_segment_num(self):
        self.video_segment_num = self.model.scheduler.num_chunks

    def _encode_audio_for_ar(self):
        self.audio_segment = self.inputs["audio_segments"][0]
        self.segment = self.audio_segment
        torch.manual_seed(self.input_info.seed)
        if (self.config.get("lazy_load", False) or self.config.get("unload_modules", False)) and not hasattr(self, "audio_encoder"):
            self.audio_encoder = self.load_audio_encoder()

        features_list = []
        for i in range(self.audio_segment.audio_array.shape[0]):
            feat = self.audio_encoder.infer_causal(self.audio_segment.audio_array[i], self.audio_sliding_processor)
            feat = self.audio_adapter.forward_audio_proj(feat, feat.shape[1])
            features_list.append(feat.squeeze(0))
        self.inputs["audio_encoder_output"] = torch.stack(features_list, dim=0)
        self.inputs["audio_encoder_output_is_chunk"] = False

    def init_run_segment(self, segment_idx, origin_audio=None, latent_audio=None):
        self.segment_idx = segment_idx
        if origin_audio is not None:
            self._encode_audio_for_each_chunk(segment_idx, origin_audio, latent_audio)

    @ProfilingContext4DebugL1(
        "Prefill reference kv",
        recorder_mode=GET_RECORDER_MODE(),
        metrics_func=monitor_cli.lightx2v_run_prefill_reference_kv_duration,
        metrics_labels=["WanAudioARRunner"],
    )
    def prefill_reference_kv(self):
        ref_latents = self.inputs["image_encoder_output"]["vae_encoder_out"]
        ref_frames = 1 if ref_latents is None else int(ref_latents.shape[1])
        self.inputs["_ar_ref_prefill"] = True
        try:
            for step_index in range(self.model.scheduler.infer_steps):
                self.model.scheduler.step_pre_ref(step_index, ref_frames)
                self.model.infer(self.inputs)
        finally:
            self.inputs.pop("_ar_ref_prefill", None)

    def run_segment(self, segment_idx=0):
        infer_steps = self.model.scheduler.infer_steps
        chunk_size = int(self.model.scheduler.chunk_size)
        start = segment_idx * chunk_size
        end = start + chunk_size
        self.model.scheduler.set_timesteps(infer_steps, device=AI_DEVICE)
        chunk_noise = self._make_ar_chunk_noise(segment_idx)
        if chunk_noise is None:
            xt = self.model.scheduler.noise[:, start:end].to(AI_DEVICE)
        else:
            xt = chunk_noise.to(AI_DEVICE)
        for step_index in range(infer_steps):
            logger.info(f"==> chunk: {segment_idx + 1} / {self.video_segment_num}, step_index: {step_index + 1} / {infer_steps}")
            with ProfilingContext4DebugL1("step_pre"):
                self.model.scheduler.step_pre(segment_idx, step_index, xt)
            with ProfilingContext4DebugL1("🚀 infer_main"):
                self.model.infer(self.inputs)
            with ProfilingContext4DebugL1("step_post"):
                xt = self.model.scheduler.step_post(xt)
            if self.progress_callback:
                current_step = (segment_idx * infer_steps) + step_index + 1
                total_all_steps = self.video_segment_num * infer_steps
                self.progress_callback((current_step / total_all_steps) * 100, 100)
        return xt

    def run_stream_segment(self, segment_idx=0):
        infer_steps = self.model.scheduler.infer_steps
        self.model.scheduler.set_timesteps(infer_steps, device=AI_DEVICE)
        chunk_noise = self._make_ar_chunk_noise(segment_idx)
        if chunk_noise is None:
            xt = self.model.scheduler.noise.to(AI_DEVICE)
        else:
            xt = chunk_noise.to(AI_DEVICE)
        for step_index in range(infer_steps):
            # logger.info(f"==> stream chunk: {segment_idx + 1}, step_index: {step_index + 1} / {infer_steps}")
            with ProfilingContext4DebugL1("step_pre"):
                self.model.scheduler.step_pre(segment_idx, step_index, xt)
            with ProfilingContext4DebugL1("🚀 infer_main"):
                self.model.infer(self.inputs)
            with ProfilingContext4DebugL1("step_post"):
                xt = self.model.scheduler.step_post(xt)
            if self.progress_callback:
                self.progress_callback(((step_index + 1) / infer_steps) * 100, 100)
        return xt

    @ProfilingContext4DebugL1("init kv cache manager")
    def init_kv_cache_manager(self):
        ref_latents = self.inputs["image_encoder_output"]["vae_encoder_out"]
        ref_num_frames = 0 if ref_latents is None else int(ref_latents.shape[1])
        self.model.transformer_infer.initialize_kv_cache(self.input_info.latent_shape, ref_num_frames=ref_num_frames)

    def _align_fixed_audio_output(self, latent_frames):
        """Publish only the frames actually produced by complete latent chunks."""
        stride = self.config["vae_stride"][0]
        decoded_frames = max(0, latent_frames * stride - (stride - 1))
        expected_frames = self.inputs["expected_frames"]
        output_frames = min(expected_frames, decoded_frames)
        self.inputs["generated_frames"] = output_frames
        self.segment.end_frame = min(self.segment.end_frame, self.segment.start_frame + output_frames)
        if self.input_info.return_result_tensor:
            self._init_result_tensors(output_frames)

    @staticmethod
    def _assemble_fixed_audio_video(chunks):
        """Assemble on CPU after the streamed GPU chunks are ready."""
        return torch.cat([chunk.cpu() for chunk in chunks], dim=2)

    @staticmethod
    def _collect_fixed_audio_chunk(chunks, chunk, index, decode_stream=None):
        """Release decoded GPU clips promptly while retaining their CPU output."""
        if chunk.device.type == "cuda" and decode_stream is not None:
            with torch.cuda.device(chunk.device), torch.cuda.stream(decode_stream):
                chunk = chunk.cpu()
        else:
            chunk = chunk.cpu()
        while len(chunks) <= index:
            chunks.append(None)
        chunks[index] = chunk

    @ProfilingContext4DebugL2("Run DiT")
    def run_main_with_fixed_audio(self):
        success = False
        try:
            logger.info("start ar audio generation")
            self.check_stop()
            self._encode_audio_for_ar()
            latent_shape = list(self.input_info.latent_shape)
            latent_shape[1] = self.inputs["audio_encoder_output"].shape[1]
            latent_shape[1] = (latent_shape[1] // self.config["ar_config"]["num_frame_per_chunk"]) * self.config["ar_config"]["num_frame_per_chunk"]
            self.input_info.latent_shape = latent_shape
            self._align_fixed_audio_output(latent_shape[1])
            self._enable_ar_chunk_noise(self.input_info.seed, latent_shape)
            self.model.scheduler.prepare(seed=self.input_info.seed, latent_shape=latent_shape, infer_steps=self.config.get("infer_steps"))
            self.get_video_segment_num()
            self._validate_prompt_travel_schedule()
            self.init_kv_cache_manager()
            self.prefill_reference_kv()
            segment_videos = []
            lazy_vae = self.config.get("lazy_load", False) or self.config.get("unload_modules", False)
            if lazy_vae:
                self.vae_decoder = self.load_vae_decoder()

            def collect_chunk(output, index):
                if not self.streaming_video_only:
                    self._collect_fixed_audio_chunk(segment_videos, output, index, vae_decoder._stream)

            try:
                with (
                    self.streaming_decode(on_chunk=collect_chunk, collect_outputs=False) as vae_decoder,
                    ProfilingContext4DebugL1(
                        f"AR chunk total {self.video_segment_num} chunks",
                        recorder_mode=GET_RECORDER_MODE(),
                        metrics_func=monitor_cli.lightx2v_run_segments_end2end_duration,
                        metrics_labels=["WanAudioARRunner"],
                    ),
                ):
                    for segment_idx in range(self.video_segment_num):
                        logger.info(f"start chunk {segment_idx + 1}/{self.video_segment_num}")
                        chunk_size = int(self.model.scheduler.chunk_size)
                        chunk_start_latent = segment_idx * chunk_size
                        self._apply_prompt_travel_for_latent(chunk_start_latent)
                        with ProfilingContext4DebugL1(
                            f"chunk end2end {segment_idx + 1}/{self.video_segment_num}",
                            recorder_mode=GET_RECORDER_MODE(),
                            metrics_func=monitor_cli.lightx2v_run_segments_end2end_duration,
                            metrics_labels=["WanAudioARRunner"],
                        ):
                            self.check_stop()
                            self.init_run_segment(segment_idx)
                            segment_latents = self.run_segment(segment_idx)
                        vae_decoder.submit(self.decode_segment_latents, segment_idx, segment_latents)
            finally:
                if lazy_vae:
                    del self.vae_decoder
                    torch.cuda.empty_cache()
                    gc.collect()

            self.set_stream_audio(self.segment.audio_array.sum(dim=0), self.config.get("audio_sr", 16000))
            if self.streaming_video_only:
                self.check_stop()
                self.end_run()
                success = True
                return {"video": None, "audio": None}
            if len(segment_videos) != self.video_segment_num or any(chunk is None for chunk in segment_videos):
                raise RuntimeError("Fixed audio decoding did not produce every output chunk")
            self.gen_video = self._assemble_fixed_audio_video(segment_videos)
            segment_videos.clear()
            self.check_stop()
            self.end_run_segment(0)
            result = self.process_images_after_vae_decoder()
            self.end_run()
            success = True
            return result
        finally:
            if getattr(self, "va_controller", None) is not None:
                controller, self.va_controller = self.va_controller, None
                controller.clear(success=success)

    # origin_audio: (4 * latent_per_chunk / fps * sr), eg. (4 * 3 / 16 * 16000)
    # latent_audio: (latent_per_chunk, audio_window * sr) eg. (3, 1.0 * 16000)
    def _encode_audio_for_each_chunk(self, segment_idx: int, origin_audio: np.ndarray, latent_audio: np.ndarray) -> torch.Tensor:
        torch.manual_seed(self._ar_chunk_seed(segment_idx))

        # used for remux output video
        end_idx = round(origin_audio.shape[0] / self._audio_processor.audio_frame_rate)
        # The first cached VAE decode has no previous temporal cache, so it emits
        # vae_stride_t - 1 fewer video frames than later chunks.
        if segment_idx == 0:
            vae_stride_t = int(self.config.get("vae_stride", [4])[0])
            end_idx = max(end_idx - max(vae_stride_t - 1, 0), 0)
            _, audio_end = self._audio_processor.get_audio_range(0, end_idx)
            origin_audio = origin_audio[origin_audio.shape[0] - audio_end :]
        origin_audio_tensor = torch.Tensor(origin_audio).float().unsqueeze(0)
        self.segment = AudioSegment(origin_audio_tensor, 0, end_idx)

        latent_audio_tensor = torch.Tensor(latent_audio).float().to(AI_DEVICE)
        latent_length = latent_audio.shape[0]
        audio_slice_list = self.audio_encoder.audio_feature_extractor(latent_audio_tensor, sampling_rate=self.config.get("audio_sr", 16000), return_tensors="pt").input_values.squeeze(0)

        audio_slice_list = audio_slice_list.to(device=AI_DEVICE, dtype=GET_DTYPE())
        audio_feat = self.audio_encoder.audio_feature_encoder(audio_slice_list, return_dict=True).last_hidden_state

        audio_feat_per_latent = self.audio_sliding_processor.audio_feat_per_latent
        left = audio_feat.shape[1] // 2 - audio_feat_per_latent // 2
        assert left >= 0
        audio_feat = audio_feat[:, left : left + audio_feat_per_latent]
        audio_feat = audio_feat.reshape(1, latent_length, audio_feat_per_latent, -1).contiguous()
        audio_feat = self.audio_adapter.forward_audio_proj(audio_feat, audio_feat.shape[1])

        self.inputs["audio_encoder_output"] = audio_feat
        self.inputs["audio_encoder_output_is_chunk"] = True

    def _enable_ar_chunk_noise(self, base_seed: int, latent_shape):
        self._ar_base_seed = int(base_seed)
        self._ar_chunk_latent_shape = list(latent_shape)
        self._ar_chunk_latent_shape[1] = int(self.config["ar_config"]["num_frame_per_chunk"])

    def _ar_chunk_seed(self, segment_idx: int) -> int:
        return int(getattr(self, "_ar_base_seed", self.input_info.seed)) + int(segment_idx)

    def _make_ar_chunk_noise(self, segment_idx: int):
        latent_shape = getattr(self, "_ar_chunk_latent_shape", None)
        if latent_shape is None:
            return None
        seed = self._ar_chunk_seed(segment_idx)
        torch.manual_seed(seed)
        generator = torch.Generator("cpu").manual_seed(seed)
        return torch.randn(*latent_shape, dtype=GET_DTYPE(), device="cpu", generator=generator)

    def save_vae_decode_state(self, segment_idx):
        self.vae_decode_states[segment_idx] = self.vae_decoder.get_decode_state()
        min_segment_idx = segment_idx - self.config.get("ar_vae_cache_chunk", 7)
        for index in list(self.vae_decode_states):
            if index < min_segment_idx:
                self.vae_decode_states.pop(index)

    def restore_vae_decode_state(self, segment_idx):
        self.vae_decoder.set_decode_state(self.vae_decode_states[segment_idx])

    def decode_live_segment(self, segment_idx, latents):
        video = self.decode_segment_latents(segment_idx, latents)
        self.save_vae_decode_state(segment_idx)
        return video

    def publish_decoded_segment(self, video, index):
        self.record_video_chunk(video)
        segment_idx, segment, duration = self._pending_vae_segments.popleft()
        self.publish_video_segment(segment_idx, video, segment, duration)

    def run_main(self):
        decoder = None
        lazy_vae = self.config.get("lazy_load", False) or self.config.get("unload_modules", False)
        try:
            self.vae_decode_states = {}
            self.va_controller = None
            self.init_run()
            self._init_va_controller()

            # fixed audio segments inputs
            if self.va_controller.reader is None:
                with sync_rank_errors("Audio/video recording") if self.va_controller.output_video_path else nullcontext():
                    return self.run_main_with_fixed_audio()

            if lazy_vae:
                self.vae_decoder = self.load_vae_decoder()
            self._pending_vae_segments = deque()
            decoder = AsyncVAEChunkDecoder.from_config(
                self.config,
                device=AI_DEVICE,
                vae_decoder=self.vae_decoder,
                on_chunk=self.publish_decoded_segment,
                dispatch_in_worker=True,
                collect_outputs=False,
            )
            logger.info("start ar audio generation")

            # steam audio input, video segment num is unlimited
            self.video_segment_num = 1000000
            segment_idx = 0
            fail_count, max_fail_count = 0, 10
            self.va_controller.before_control()

            if self.config.get("ar_config", {}).get("local_attn_size", -1) == -1:
                raise ValueError("seko_talk_ar stream requires ar_config.local_attn_size for rolling KV cache.")

            latent_shape = list(self.input_info.latent_shape)
            latent_shape[1] = self.config["ar_config"]["num_frame_per_chunk"]
            self.input_info.latent_shape = latent_shape
            self._enable_ar_chunk_noise(self.input_info.seed, latent_shape)
            self.model.scheduler.prepare(seed=self._ar_chunk_seed(0), latent_shape=latent_shape, infer_steps=self.config.get("infer_steps"))
            self.init_kv_cache_manager()
            self.prefill_reference_kv()

            while True:
                control = self.va_controller.next_control()
                if control.action == "blank_to_voice":
                    restore_idx = int(control.data.view(-1)[0].item())
                    # restor new idx must be less than current segment idx
                    if restore_idx >= 0 and restore_idx + 1 < segment_idx:
                        logger.warning(f"restore segment idx: {segment_idx} -> {restore_idx + 1}")
                        decoder.synchronize()
                        self.restore_vae_decode_state(restore_idx)
                        segment_idx = restore_idx + 1
                elif control.action == "wait":
                    time.sleep(0.01)
                    continue

                origin_audio, latent_audio, valid_duration = self.va_controller.reader.get_audio_segment()
                if origin_audio is None or latent_audio is None:
                    fail_count += 1
                    logger.warning(f"Failed to get audio chunk {fail_count} times")
                    if fail_count > max_fail_count:
                        raise Exception(f"Failed to get audio chunk {fail_count} times, stop reader")
                    continue

                with ProfilingContext4DebugL1(f"stream segment end2end {segment_idx}"):
                    try:
                        # reset pause signal
                        self.pause_signal = False
                        self.can_pause = valid_duration <= 1e-5
                        self._apply_silence_voice_prompt(self.can_pause)
                        self.init_run_segment(segment_idx, origin_audio, latent_audio)
                        self.model.scheduler.prepare(seed=self._ar_chunk_seed(segment_idx), latent_shape=latent_shape, infer_steps=self.config.get("infer_steps"))
                        self.check_stop()
                        latents = self.run_stream_segment(segment_idx)
                        self.check_stop()
                        self._pending_vae_segments.append((segment_idx, self.segment, valid_duration))
                        decoder.submit(self.decode_live_segment, segment_idx, latents)
                        segment_idx += 1
                        fail_count = 0
                    except Exception as e:
                        if "pause_signal, pause running" in str(e):
                            logger.warning(f"model infer audio pause: {e}, should continue")
                        else:
                            raise
        finally:
            try:
                if decoder is not None:
                    decoder.finish()
            finally:
                if self.va_controller is not None:
                    controller, self.va_controller = self.va_controller, None
                    controller.clear(success=False)
                if decoder is not None:
                    self.vae_decoder.reset_decode_state()
                    if lazy_vae:
                        del self.vae_decoder
                self.vae_decode_states = {}
                if hasattr(self.model, "inputs"):
                    self.end_run()
