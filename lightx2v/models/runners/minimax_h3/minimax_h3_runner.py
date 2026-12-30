import math
import os
from contextlib import suppress

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from loguru import logger

from lightx2v.common.request import AudioVideoState, get_input_value
from lightx2v.models.audio_encoders.hf.minimax_h3 import MiniMaxH3AudioVAE
from lightx2v.models.input_encoders.hf.minimax_h3 import MiniMaxH3MpsQwen3VLTextEncoder, MiniMaxH3Qwen3VLTextEncoder
from lightx2v.models.networks.minimax_h3.infer.offload.transformer_infer import MiniMaxH3OffloadTransformerInfer
from lightx2v.models.networks.minimax_h3.lora import MiniMaxH3LoraAdapter
from lightx2v.models.networks.minimax_h3.model import MiniMaxH3Model
from lightx2v.models.networks.minimax_h3.packing import (
    FPS,
    FRAMES_PER_CHUNK,
    TEXT_TAG,
    align_num_frames,
    audio_latent_num_frames,
    prepare_keyframe_image,
    resolve_canvas_size,
    unpack_audio_tokens,
    unpatchify_video_tokens,
    validate_t2av_geometry,
)
from lightx2v.models.networks.minimax_h3.packing_ref2av import (
    DEFAULT_REFERENCE_IMAGE_RESIZE_MODE,
    MAX_REFERENCES,
    MAX_REFERENCE_AUDIOS,
    MAX_REFERENCE_IMAGES,
    MAX_REFERENCE_VIDEOS,
    REFERENCE_IMAGE_RESIZE_MODES,
    MiniMaxH3PreparedReference,
    decode_reference_audio,
    decode_reference_video,
    prepare_reference_frames,
    prepare_reference_image,
    prepare_reference_waveform,
    resample_reference_frames,
    trim_reference_num_frames,
)
from lightx2v.models.runners.default_runner import DefaultRunner
from lightx2v.models.schedulers.minimax_h3 import MiniMaxH3Scheduler
from lightx2v.models.schedulers.minimax_h3.resampling import validate_draft_steps, validate_resample_start_step
from lightx2v.models.video_encoders.hf.minimax_h3 import MiniMaxH3VideoVAE
from lightx2v.models.video_encoders.hf.minimax_h3_causal.video_writer import MiniMaxH3StreamingVideoWriter
from lightx2v.server.metrics import monitor_cli
from lightx2v.utils.audio_io import Audio
from lightx2v.utils.envs import DTYPE_MAP, GET_RECORDER_MODE
from lightx2v.utils.image_io import load_rgb_image
from lightx2v.utils.parallel import is_main_process, sync_rank_errors
from lightx2v.utils.profiler import ProfilingContext4DebugL1, ProfilingContext4DebugL2
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v.utils.video_io import DEFAULT_X264_OPTIONS, resize_rgb_frames
from lightx2v_platform.base.global_var import AI_DEVICE

torch_device_module = getattr(torch, AI_DEVICE)


def build_minimax_h3_model_with_lora(config, model_kwargs, lora_configs):
    """Build H3 with either a dynamic LoRA branch or load-time merging."""
    if config.get("lora_mode", "merge") in ("separate", "consumer"):
        if len(lora_configs) != 1:
            raise ValueError("MiniMax-H3 dynamic LoRA currently accepts exactly one lora_configs entry")
        lora_config = lora_configs[0]
        if not lora_config.get("path"):
            raise ValueError("MiniMax-H3 dynamic LoRA requires lora_configs[0].path")
        model_kwargs.update(
            lora_path=lora_config["path"],
            lora_strength=lora_config.get("strength", 1.0),
            lora_alpha=lora_config.get("alpha"),
        )
        return MiniMaxH3Model(**model_kwargs)
    if config.get("dit_quantized", False):
        raise ValueError("MiniMax-H3 merged LoRA inference requires original, non-quantized DiT weights")
    if config.get("lazy_load", False):
        raise ValueError("MiniMax-H3 lazy loading does not support LoRA merging")

    model = MiniMaxH3Model(**model_kwargs)
    MiniMaxH3LoraAdapter(model).apply_lora(lora_configs)
    return model


@RUNNER_REGISTER("minimax_h3")
class MiniMaxH3Runner(DefaultRunner):
    """Native MiniMax-H3 audio-video runner.

    Transformer, text-encoder, and VAE residency are configured independently.
    ``cpu_offload`` controls only the transformer, while
    ``text_encoder_cpu_offload`` and ``vae_cpu_offload`` control the native
    Qwen3-VL conditioner and both native VAEs. This mirrors Wan's component
    offload behavior while keeping Diffusers out of the runtime dependency
    graph.
    """

    input_info_state = AudioVideoState

    supported_lora_modes = ("merge", "separate", "consumer")

    _WARMUP_SHAPES = (
        (480, 480, 158),  # aligned from a 6-second request
        (544, 960, 124),
    )
    _WARMUP_PROMPTS = (
        "A fox crosses a snowy trail.",
        "A camera glides along the edge of a mountain lake at sunrise. Thin clouds drift over the peaks and their reflections ripple across the water. A small wooden boat creaks against the dock as birds call from a stand of pines on the far shore.",
    )
    _WARMUP_STEP_COUNT = 2

    def __init__(self, config):
        if config.get("lazy_load", False) or config.get("unload_modules", False):
            raise NotImplementedError("MiniMax-H3 does not support lazy_load or unload_modules yet; use the released sharded checkpoint with model or block CPU offload.")
        self.video_writer = None
        super().__init__(config)
        self.loaded_transformer_partition = "transformer_ref" if config.get("model_variant") == "ref2av" else "transformer"

    def close(self):
        super().close()
        for encoder in getattr(self, "text_encoders", None) or ():
            encoder.unload_text_encoder()
        if self.config.get("cpu_weight_store"):
            self.model = self.text_encoders = self.video_vae = self.audio_vae = None

    def init_modules(self):
        super().init_modules()
        self.run_input_encoder = self._run_input_encoder_local_h3
        if self.model is not None and self.model.prepost_resident:
            self.model.pre_weight.to_cuda()
            self.model.post_weight.to_cuda()
            logger.info("MiniMax-H3 pre/post weights will remain on the accelerator across requests")

    def get_warmup_feature_caching_modes(self):
        if self.config["model_cls"] == "minimax_h3":
            return ("NoCaching", "DPCache")
        return super().get_warmup_feature_caching_modes()

    @ProfilingContext4DebugL1("Warmup")
    def run_warmup(self):
        task = self.config["model_variant"]

        if task == "ref2av" and self.config.get("vae_use_compile", False):
            height, width, _ = self._WARMUP_SHAPES[0]
            pixels = torch.zeros((1, 3, self.video_vae.clip_length, height, width))
            self.video_vae.encode_condition(pixels, video=True, return_cpu=False)
            torch_device_module.synchronize()
            del pixels

        for warmup_index, (height, width, num_frames) in enumerate(self._WARMUP_SHAPES):
            logger.info(f"Warmup {task}: {height}x{width}x{num_frames}")
            transformer_offloaded = not self.config.get("cpu_offload", False)
            try:
                self.scheduler.generator = None
                self._prepare_warmup_inputs(warmup_index, task, height, width, num_frames)
                self.inputs = self._run_input_encoder_local_h3()
                self.init_run()

                for step_index in range(min(self._WARMUP_STEP_COUNT, self.scheduler.infer_steps)):
                    self.scheduler.step_pre(step_index, warmup=True)
                    self.model.infer(self.inputs)
                    self.scheduler.step_post()
                video_rows = self.scheduler.video_latents
                audio_rows = self.scheduler.audio_latents

                if self.config.get("cpu_offload", False):
                    self._offload_transformer()
                    transformer_offloaded = True

                self.run_vae_decoder(video_rows, audio_rows)
                torch_device_module.synchronize()
            finally:
                if self.config.get("cpu_offload", False) and not transformer_offloaded:
                    with suppress(Exception):
                        self._offload_transformer()
                self.clear_warmup_state()

        logger.info("[Warmup] Warmup completed")
        self._maybe_freeze_gc()

    def _prepare_warmup_inputs(self, warmup_index, task, height, width, num_frames):
        self.input_info = self.get_input_info_type(task)(
            task=task,
            seed=0,
            prompt=self._WARMUP_PROMPTS[warmup_index],
            size=[height, width],
            num_frames=num_frames,
            return_result_tensor=True,
        )
        image = Image.new("RGB", (width, height), color=0)
        if task in ("i2av", "fl2av", "ref2av"):
            self.input_info.image_path = [image] if task == "ref2av" else image
        if task in ("l2av", "fl2av"):
            self.input_info.last_frame_path = image.copy() if task == "fl2av" else image

    def clear_conditioning_state(self):
        self.condition_video_latents = []
        self.condition_audio_latents = []
        self.keyframe_anchors = ()
        self.prepared_references = None
        self.source_video_latents = None
        self.source_audio_latents = None

    def clear_warmup_state(self):
        self.scheduler.clear()
        self.clear_conditioning_state()
        self.input_info = None
        self.__dict__.pop("inputs", None)

    def end_run(self):
        try:
            if self.video_writer is not None:
                self.video_writer.close()
        finally:
            self.video_writer = None
            self.clear_conditioning_state()
            super().end_run()

    def init_scheduler(self):
        self.scheduler = MiniMaxH3Scheduler(self.config)

    @ProfilingContext4DebugL2("Load models")
    def load_model(self):
        if self.config.get("h3_rocm_wmma", False):
            from lightx2v.models.networks.minimax_h3.rocm_staging import validate_config

            validate_config(self.config)
            self.config.setdefault("use_fused_qkv", False)
            # On a unified-memory device, stage conditioning, DiT and decoding
            # in separate phases rather than keeping all three checkpoints live.
            self.model = self.video_vae = self.audio_vae = None
            self.text_encoders = []
            return
        if self.config.get("h3_rocm_sparse", False):
            raise ValueError("h3_rocm_sparse requires h3_rocm_wmma")
        if self._is_mps_low_memory_streaming():
            self._validate_mps_low_memory_streaming_config()
        self.model = self.load_transformer()
        if self.config.get("dit_release_block_offload_buffers", False):
            self.model.release_block_offload_buffers()
        self.text_encoders = self.load_text_encoder()
        if self._is_mps_low_memory_streaming():
            self.video_vae = None
            self.audio_vae = None
            return
        self.video_vae, self.audio_vae = self.load_vae()

    def _is_mps_low_memory_streaming(self):
        return AI_DEVICE == "mps" and self.config.get("model_variant") == "fl2av" and self.config.get("dit_disk_streaming", False) and self.config.get("text_encoder_disk_streaming", False)

    def _validate_mps_low_memory_streaming_config(self):
        if not self.config.get("text_encoder_release_block_offload_buffers", False):
            raise ValueError("MiniMax-H3 MPS low-memory streaming requires text_encoder_release_block_offload_buffers=true.")
        if self.config.get("warmup", False):
            raise ValueError("MiniMax-H3 MPS low-memory streaming requires warmup=false in the first implementation.")

    def load_transformer(self):
        model_kwargs = {
            "model_path": self.config["model_path"],
            "config": self.config,
            "device": self.init_device,
        }
        lora_configs = self.config.get("lora_configs")
        if lora_configs:
            return build_minimax_h3_model_with_lora(
                self.config,
                model_kwargs,
                lora_configs,
            )
        return MiniMaxH3Model(**model_kwargs)

    def load_text_encoder(self):
        if self.config.get("text_encoder_disk_streaming", False):
            return [MiniMaxH3MpsQwen3VLTextEncoder(self.config)]
        return [MiniMaxH3Qwen3VLTextEncoder(self.config)]

    @staticmethod
    def _validate_vae_decode_tile_shapes(tile_shapes, video_vae):
        if not isinstance(tile_shapes, dict):
            raise ValueError("vae_decode_tile_shape must map 'HEIGHTxWIDTH' to [tile_height, tile_width]")

        ratio = video_vae.spatial_compression_ratio
        overlap_height = video_vae.tile_sample_min_overlap_height
        overlap_width = video_vae.tile_sample_min_overlap_width
        for resolution, tile_shape in tile_shapes.items():
            if not isinstance(resolution, str):
                raise ValueError(f"invalid VAE tile resolution: {resolution!r}")
            dimensions = resolution.split("x")
            if len(dimensions) != 2:
                raise ValueError(f"invalid VAE tile resolution: {resolution!r}")
            height_text, width_text = dimensions
            if not height_text.isdigit() or not width_text.isdigit():
                raise ValueError(f"invalid VAE tile resolution: {resolution!r}")
            height = int(height_text)
            width = int(width_text)
            if height <= 0 or width <= 0 or resolution != f"{height}x{width}":
                raise ValueError(f"invalid VAE tile resolution: {resolution!r}")

            shape_is_pair = isinstance(tile_shape, (list, tuple)) and len(tile_shape) == 2
            if not shape_is_pair:
                raise ValueError(f"VAE decode tile shape for {resolution} must contain two integers, got {tile_shape!r}")
            tile_height, tile_width = tile_shape
            if type(tile_height) is not int or type(tile_width) is not int:
                raise ValueError(f"VAE decode tile shape for {resolution} must contain two integers, got {tile_shape!r}")

            if tile_height % ratio or tile_width % ratio:
                raise ValueError(f"VAE decode tile shape for {resolution} must be divisible by {ratio}, got {tile_shape}")
            if tile_height <= overlap_height or tile_width <= overlap_width:
                raise ValueError(f"VAE decode tile shape for {resolution} must be larger than the tile overlap, got {tile_shape}")

    def load_vae(self):
        cpu_offload = self.config.get("vae_cpu_offload", self.config.get("cpu_offload", False))
        video_vae_quantized = self.config.get("video_vae_quantized", False)
        video_vae_quant_scheme = self.config["video_vae_quant_scheme"] if video_vae_quantized else None
        video_vae_quantized_ckpt = self.config["video_vae_quantized_ckpt"] if video_vae_quantized else None
        vae_sensitive_layer_dtype = DTYPE_MAP[self.config.get("vae_sensitive_layer_dtype", "fp32")]
        video_vae = MiniMaxH3VideoVAE.from_pretrained(
            self.config["model_path"],
            device=AI_DEVICE,
            cpu_offload=cpu_offload,
            checkpoint_path=video_vae_quantized_ckpt,
            quant_scheme=video_vae_quant_scheme,
            encoder_conv_mode=self.config.get("vae_encoder_conv_mode", "torch"),
            use_rocm_wmma=self.config.get("h3_rocm_wmma", False),
            sensitive_layer_dtype=vae_sensitive_layer_dtype,
            use_compile=self.config.get("vae_use_compile", False),
            attn_type=self.config.get("vae_attn_type", "torch_sdpa"),
            offload_granularity=self.config.get("video_vae_offload_granularity", "model"),
            cpu_weight_store=self.config.get("cpu_weight_store"),
            shared_cpu_config=self.config if self.config.get("video_vae_shared_cpu_weights", False) else None,
        )
        self._vae_decode_tile_shapes = self.config.get("vae_decode_tile_shape", {})
        self._validate_vae_decode_tile_shapes(self._vae_decode_tile_shapes, video_vae)
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        if self.config.get("vae_encode_parallel", False):
            if world_size > 1:
                video_vae.enable_encode_parallel()
                logger.info(f"MiniMax-H3 spatiotemporal-tile VAE encode parallel enabled over {world_size} ranks")
            else:
                logger.info("MiniMax-H3 VAE encode parallel disabled for single-rank inference")
        if self.config.get("vae_decode_parallel", False):
            if world_size > 1:
                tile_batch_size = self.config.get("vae_decode_tile_batch_size", 1)
                video_vae.enable_decode_parallel(tile_batch_size=tile_batch_size)
                logger.info(f"MiniMax-H3 VAE tile parallelism enabled over {world_size} ranks, up to {tile_batch_size} tiles per decoder call")
            else:
                logger.info("MiniMax-H3 VAE spatiotemporal tile parallelism disabled for single-rank inference")
        audio_vae = MiniMaxH3AudioVAE.from_pretrained(self.config["model_path"], device=AI_DEVICE, cpu_offload=cpu_offload, cpu_weight_store=self.config.get("cpu_weight_store"))
        configured_sample_rate = int(self.config.get("audio_sampling_rate", audio_vae.sampling_rate))
        if configured_sample_rate != audio_vae.sampling_rate:
            raise ValueError(f"MiniMax-H3 audio_sampling_rate must match the Audio VAE checkpoint: config={configured_sample_rate}, checkpoint={audio_vae.sampling_rate}")
        return video_vae, audio_vae

    def _resolve_request_geometry(self, geometry_image=None):
        if self.input_info.size:
            if len(self.input_info.size) != 2:
                raise ValueError(f"MiniMax-H3 size must be [height, width], got {self.input_info.size}")
            height, width = (int(value) for value in self.input_info.size)
        elif geometry_image is not None:
            height, width = resolve_canvas_size(*geometry_image.size)
            self.input_info.size = [height, width]
        else:
            height = int(get_input_value(self.config, "size")[0])
            width = int(get_input_value(self.config, "size")[1])
            self.input_info.size = [height, width]

        requested_frames = int(self.input_info.num_frames or get_input_value(self.config, "num_frames", 124))
        num_frames = align_num_frames(requested_frames)
        if num_frames != requested_frames:
            logger.warning(f"MiniMax-H3 frame count must be 17*n+5; aligning {requested_frames} upward to {num_frames}")
        validate_t2av_geometry(num_frames, height, width)
        self.input_info.num_frames = num_frames
        self.request_height = height
        self.request_width = width
        self.request_num_frames = num_frames

    @ProfilingContext4DebugL1(
        "Run Text Encoder",
        recorder_mode=GET_RECORDER_MODE(),
        metrics_func=monitor_cli.lightx2v_run_text_encode_duration,
        metrics_labels=["MiniMaxH3Runner"],
    )
    def run_text_encoder(self, input_info, keyframes=None, references=None):
        negative_prompt = (input_info.negative_prompt or "").strip()
        if negative_prompt:
            logger.warning("MiniMax-H3 is guidance-distilled; negative_prompt is ignored")
        return self.text_encoders[0].infer(input_info.prompt, image_list=keyframes, references=references)

    def _prepare_keyframes(self):
        task = self.input_info.task
        if task == "i2av":
            if not self.input_info.image_path:
                raise ValueError("MiniMax-H3 i2av requires exactly one --image_path")
            values, anchors = [self.input_info.image_path], ("first",)
        elif task == "l2av":
            if not self.input_info.last_frame_path:
                raise ValueError("MiniMax-H3 l2av requires --last_frame_path")
            values, anchors = [self.input_info.last_frame_path], ("last",)
        elif task == "fl2av":
            if not self.input_info.image_path or not self.input_info.last_frame_path:
                raise ValueError("MiniMax-H3 fl2av requires --image_path and --last_frame_path")
            values, anchors = [self.input_info.image_path, self.input_info.last_frame_path], ("first", "last")
        else:
            return [], ()
        images = [load_rgb_image(value) for value in values]
        self._resolve_request_geometry(images[0])
        images = [prepare_keyframe_image(image, self.request_height, self.request_width, stretch=index == 0) for index, image in enumerate(images)]
        return images, anchors

    def _prepare_references(self, sources, *, resize_pool=None, audio_sampling_rate=None):
        entries = [{kind: path} for kind, paths in sources.items() for path in paths]
        if not entries:
            raise ValueError("MiniMax-H3 ref2av requires --image_path, --video_path, or --audio_path")
        if len(entries) > MAX_REFERENCES:
            raise ValueError(f"MiniMax-H3 ref2av accepts at most {MAX_REFERENCES} references")
        kinds = ["image" if "image" in entry else "video" if "video" in entry else "audio" for entry in entries]
        if kinds.count("image") > MAX_REFERENCE_IMAGES or kinds.count("video") > MAX_REFERENCE_VIDEOS:
            raise ValueError("MiniMax-H3 ref2av reference image/video count exceeds 9/3")
        if kinds.count("audio") > MAX_REFERENCE_AUDIOS:
            raise ValueError(f"MiniMax-H3 ref2av accepts at most {MAX_REFERENCE_AUDIOS} audio references")
        if all(kind == "audio" for kind in kinds):
            raise ValueError("MiniMax-H3 ref2av does not allow audio-only references")

        resize_mode = self.config.get("reference_image_resize_mode", DEFAULT_REFERENCE_IMAGE_RESIZE_MODE)
        if resize_mode not in REFERENCE_IMAGE_RESIZE_MODES:
            raise ValueError(f"reference_image_resize_mode must be one of {REFERENCE_IMAGE_RESIZE_MODES}, got {resize_mode!r}")

        references = []
        max_duration = self.request_num_frames / FPS
        for entry, kind in zip(entries, kinds):
            if kind == "image":
                image = load_rgb_image(entry["image"])
                prepared = prepare_reference_image(image, target_width=self.request_width, target_height=self.request_height, mode=resize_mode, resize_pool=resize_pool)
                logger.info(f"MiniMax-H3 reference image resized with {resize_mode!r}: {image.width}x{image.height} -> {prepared.width}x{prepared.height}")
                references.append(MiniMaxH3PreparedReference("image", image=prepared))
                continue
            if kind == "video":
                video = entry["video"]
                if isinstance(video, MiniMaxH3PreparedReference):
                    references.append(video)
                    continue
                soundtrack = None
                if isinstance(video, (str, os.PathLike)):
                    frames, fps, decoded_soundtrack = decode_reference_video(video)
                    if decoded_soundtrack is not None:
                        waveform, sample_rate = decoded_soundtrack
                        soundtrack = Audio(
                            waveform=waveform,
                            sampling_rate=int(entry.get("sample_rate", sample_rate)),
                        )
                else:
                    frames = np.asarray(video)
                    fps = FPS
                frames = resample_reference_frames(frames, float(entry.get("fps", fps)))
                edge = self.config.get("h3_reference_video_long_edge")
                if edge is None:
                    frames = prepare_reference_frames(frames, self.request_num_frames)
                else:
                    frames = self._resize_motion_reference(frames, edge)
                reference = MiniMaxH3PreparedReference("video", has_audio=soundtrack is not None, frames=frames)
                if soundtrack is not None:
                    waveform = soundtrack.waveform.squeeze(0) if soundtrack.waveform.ndim == 3 else soundtrack.waveform
                    reference.waveform = prepare_reference_waveform(waveform, soundtrack.sampling_rate, audio_sampling_rate or self.audio_vae.sampling_rate, max_duration)
                references.append(reference)
                continue
            references.append(self._prepare_reference_audio(entry["audio"], audio_sampling_rate))
        return references

    def _resize_motion_reference(self, frames, edge):
        if not isinstance(edge, int) or edge < 32 or edge % 32:
            raise ValueError("h3_reference_video_long_edge must be a positive multiple of 32")
        frames = frames[: self.request_num_frames]
        # Complete the last H3 chunk for a 24 fps clip (e.g. 240 -> 243)
        # without dropping the final motion samples or stretching short clips.
        missing = self.request_num_frames - len(frames)
        if 0 < missing <= 3 and len(frames):
            frames = np.concatenate((frames, np.repeat(frames[-1:], missing, axis=0)))
        h, w = frames.shape[1:3]
        scale = min(1.0, edge / max(h, w))
        height, width = (max(32, 32 * round(value * scale / 32)) for value in (h, w))
        if (height, width) != (h, w):
            frames = resize_rgb_frames(frames, height, width, workers=2)
        return frames

    def _prepare_reference_audio(self, value, audio_sampling_rate=None):
        target_rate = audio_sampling_rate or self.audio_vae.sampling_rate
        if isinstance(value, (str, os.PathLike)):
            waveform, sample_rate = decode_reference_audio(value)
        else:
            waveform, sample_rate = torch.as_tensor(value), target_rate
        if waveform.ndim == 3:
            waveform = waveform.squeeze(0)
        waveform = prepare_reference_waveform(waveform, int(sample_rate), target_rate, self.request_num_frames / FPS)
        return MiniMaxH3PreparedReference("audio", has_audio=True, waveform=waveform)

    def _ensure_vae_loaded(self):
        if self.video_vae is None or self.audio_vae is None:
            self.video_vae, self.audio_vae = self.load_vae()

    def _release_low_memory_vae(self):
        if self._is_mps_low_memory_streaming() and (self.video_vae is not None or self.audio_vae is not None):
            self.video_vae = None
            self.audio_vae = None
            self.maybe_empty_cache(force=True, collect_garbage=True)

    def _encode_keyframes(self, keyframes):
        latents = []
        for image in keyframes:
            pixels = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)[None, :, None].float().div_(255.0)
            latents.append(self.video_vae.encode_condition(pixels, video=False))
        return latents

    def _encode_references(self, references):
        video_latents, audio_latents = [], []
        for reference in references:
            if reference.kind != "audio":
                if reference.kind == "image":
                    pixels = torch.from_numpy(np.asarray(reference.image).copy()).permute(2, 0, 1)[None, :, None].float().div_(255.0)
                    latent = self.video_vae.encode_condition(pixels, video=False)
                else:
                    frames = reference.frames[: trim_reference_num_frames(reference.frames.shape[0])]
                    pixels = torch.from_numpy(frames.copy()).permute(3, 0, 1, 2)[None].float().div_(255.0)
                    latent = self.video_vae.encode_condition(pixels, video=True)
                reference.num_latent_frames = latent.shape[2]
                reference.latent_height, reference.latent_width = latent.shape[3:]
                video_latents.append(latent)
            if reference.has_audio:
                latent = self.audio_vae.encode(reference.waveform)
                reference.num_audio_latents = latent.shape[-1]
                audio_latents.append(latent)
        return video_latents, audio_latents

    def _resample_option(self, key, default=None):
        value = getattr(self.input_info, key, None)
        return get_input_value(self.config, key, default) if value is None else value

    def _read_resampling_source(self, source):
        height, width = self.request_height, self.request_width
        with sync_rank_errors("MiniMax-H3 source video preparation"):
            frames, fps, soundtrack = decode_reference_video(source)
            if not math.isfinite(fps) or abs(fps - FPS) > 1e-4:
                raise ValueError(f"Source video must have {FPS} fps; got {fps}. Convert it explicitly before regeneration")
            if len(frames) != self.request_num_frames:
                raise ValueError(f"Source video has {len(frames)} frames; request has {self.request_num_frames}. Regeneration preserves duration and does not trim or pad video")
            if soundtrack is None:
                raise ValueError("Source video has no soundtrack. MiniMax-H3 regeneration requires a source video with audio")

            source_size = frames.shape[1:3]
            workers = self.config.get("resample_resize_workers", 4)
            world_size = dist.get_world_size() if self.config.get("resample_resize_parallel", True) and dist.is_initialized() else 1
            if world_size == 1 or source_size == (height, width):
                return resize_rgb_frames(frames, height, width, workers=workers), soundtrack, source_size

            # Gather equally sized uint8 slices before CPU normalization.
            chunk_size = (len(frames) + world_size - 1) // world_size
            start = dist.get_rank() * chunk_size
            frames = frames[start : start + chunk_size]
            count = len(frames)
            if count:
                frames = resize_rgb_frames(frames, height, width, workers=workers)
            device = "cpu" if dist.get_backend() == "gloo" else AI_DEVICE
            if count == chunk_size:
                local = torch.from_numpy(frames).to(device)
            else:
                local = torch.zeros((chunk_size, height, width, 3), dtype=torch.uint8, device=device)
                if count:
                    local[:count].copy_(torch.from_numpy(frames))
            del frames
            gathered = torch.empty((chunk_size * world_size, height, width, 3), dtype=torch.uint8, device=device)

        dist.all_gather_into_tensor(gathered, local)
        return gathered[: self.request_num_frames].cpu().numpy(), soundtrack, source_size

    def _prepare_resampling_source(self):
        """Resize source RGB to the target canvas, then encode clean AV.

        Same-size inputs skip resizing. Video encoding uses the existing
        seed-42 posterior sample; audio encoding uses the posterior mean.
        """
        self.source_video_latents = None
        self.source_audio_latents = None
        source = self._resample_option("resample_source_video")
        draft_steps = validate_draft_steps(getattr(self.input_info, "draft_steps", None), self.scheduler.infer_steps)
        if draft_steps is not None and source:
            raise ValueError("MiniMax-H3 draft_steps cannot be combined with resample_source_video")
        if not source:
            return
        validate_resample_start_step(self._resample_option("resample_start_step", 1), self.scheduler.infer_steps)
        frames, soundtrack, (source_height, source_width) = self._read_resampling_source(source)
        self._ensure_vae_loaded()
        pixels = torch.from_numpy(frames).permute(3, 0, 1, 2)[None].float().div_(255.0)
        self.source_video_latents = self.video_vae.encode_condition(pixels, video=True).float()
        del pixels, frames
        # Align samples to H3's rounded 40 Hz audio latent count, removing
        # only codec padding / the final fractional hop. No temporal resize.
        num_samples = audio_latent_num_frames(self.request_num_frames) * self.audio_vae.hop_length
        waveform, sample_rate = soundtrack
        waveform = prepare_reference_waveform(waveform, sample_rate, self.audio_vae.sampling_rate, self.request_num_frames / FPS + 0.1)
        missing = num_samples - waveform.shape[-1]
        if missing > self.audio_vae.sampling_rate / FPS:
            raise ValueError("Source audio is more than one video frame shorter than the requested clip; refusing an implicit duration change")
        waveform = torch.nn.functional.pad(waveform, (0, max(0, missing)))[:, :num_samples].contiguous()
        self.source_audio_latents = self.audio_vae.encode(waveform).float()
        logger.info(f"MiniMax-H3 RGB regeneration source {source}: {source_width}x{source_height} -> {self.request_width}x{self.request_height}, audio=source")

    def _stage_rocm_inputs(self, task):
        from lightx2v.models.networks.minimax_h3.rocm_staging import prefetch_dit
        from lightx2v.models.runners.minimax_h3.rocm_h3_cache import prepare_conditions, prepare_keyframes

        draft_steps = validate_draft_steps(getattr(self.input_info, "draft_steps", None), self.scheduler.infer_steps)
        if self._resample_option("resample_source_video") or draft_steps is not None:
            raise ValueError("H3 ROCm staging does not support resampling or truncated schedules")
        prompt = self.input_info.prompt
        with prefetch_dit(self.config, self.loaded_transformer_partition):
            if task == "ref2av":
                self._resolve_request_geometry()
                sources = {"image": self.input_info.image_path, "video": self.input_info.video_path, "audio": self.input_info.audio_path}
                self.prepared_references, latents, embeddings = prepare_conditions(self, prompt, sources, self.config.get("h3_reference_cache_dir"), self.config.get("config_json"))
                self.condition_video_latents, self.condition_audio_latents = latents
            elif task in ("i2av", "fl2av", "l2av"):
                keyframes, self.keyframe_anchors = self._prepare_keyframes()
                self.condition_video_latents, embeddings = prepare_keyframes(self, prompt, keyframes)
            else:
                raise ValueError("H3 ROCm staging supports i2av, l2av, fl2av and ref2av")
        self.maybe_empty_cache(force=True, collect_garbage=True)
        self.model = self.load_transformer()
        self.model.set_scheduler(self.scheduler)
        return embeddings

    @ProfilingContext4DebugL2("Run Input Encoder")
    def _run_input_encoder_local_h3(self):
        task = self.input_info.task
        if self.loaded_transformer_partition == "transformer_ref" and task != "ref2av":
            raise ValueError(f"MiniMax-H3 transformer_ref only supports ref2av requests; received task {task!r}. Use model_variant='fl2av' for base-transformer tasks.")
        self.clear_conditioning_state()
        if self.config.get("h3_rocm_wmma", False):
            text_encoder_output = self._stage_rocm_inputs(task)
        elif task == "ref2av":
            self._resolve_request_geometry()
            reference_sources = {
                "image": self.input_info.image_path,
                "video": self.input_info.video_path,
                "audio": self.input_info.audio_path,
            }
            self.prepared_references = self._prepare_references(reference_sources)
            text_encoder_output = self.run_text_encoder(self.input_info, references=self.prepared_references)
            with ProfilingContext4DebugL1(
                "Run VAE Encoder",
                recorder_mode=GET_RECORDER_MODE(),
                metrics_func=monitor_cli.lightx2v_run_vae_encoder_image_duration,
                metrics_labels=["MiniMaxH3Runner"],
            ):
                self.condition_video_latents, self.condition_audio_latents = self._encode_references(self.prepared_references)
        else:
            keyframes, self.keyframe_anchors = self._prepare_keyframes()
            if task == "t2av":
                self._resolve_request_geometry()
            text_encoder_output = self.run_text_encoder(self.input_info, keyframes=keyframes)
            if keyframes:
                with ProfilingContext4DebugL1(
                    "Run VAE Encoder",
                    recorder_mode=GET_RECORDER_MODE(),
                    metrics_func=monitor_cli.lightx2v_run_vae_encoder_image_duration,
                    metrics_labels=["MiniMaxH3Runner"],
                ):
                    self.condition_video_latents = self._encode_keyframes(keyframes)
        tags = text_encoder_output["text_token_tags"]
        if tags.ndim != 1:
            raise ValueError("MiniMax-H3 conditioner token tags must be one-dimensional")
        if task == "t2av" and not bool((tags == TEXT_TAG).all()):
            raise ValueError("MiniMax-H3 t2av conditioner returned non-text modality rows")
        self.maybe_empty_cache()
        return {"text_encoder_output": text_encoder_output}

    _run_input_encoder_local_t2av = _run_input_encoder_local_h3
    _run_input_encoder_local_i2av = _run_input_encoder_local_h3

    @ProfilingContext4DebugL2("Prepare DiT")
    def init_run(self):
        prompt_embeds = self.inputs["text_encoder_output"]["prompt_embeds"]
        self.scheduler.prepare(
            seed=self.input_info.seed,
            num_frames=self.request_num_frames,
            height=self.request_height,
            width=self.request_width,
            text_token_tags=self.inputs["text_encoder_output"]["text_token_tags"],
            keyframe_anchors=self.keyframe_anchors,
            condition_video_latents=self.condition_video_latents,
            condition_audio_latents=self.condition_audio_latents,
            references=self.prepared_references,
            source_video_latents=self.source_video_latents,
            source_audio_latents=self.source_audio_latents,
            resample_start_step=self._resample_option("resample_start_step", 1),
            draft_steps=getattr(self.input_info, "draft_steps", None),
        )
        logger.info(
            "MiniMax-H3 packed layout: "
            f"text={prompt_embeds.shape[0]}, audio={self.scheduler.audio_latents.shape[0]}, "
            f"video={self.scheduler.video_latents.shape[0]}, total={self.scheduler.layout.sequence_length}"
        )
        if self.scheduler.start_step_index == self.scheduler.infer_steps:
            logger.info("MiniMax-H3 resample_start_step reached the clean endpoint; decoding VAE-encoded source with zero DiT evaluations")
            return
        if not self.config.get("cpu_offload", False):
            logger.info("MiniMax-H3 transformer is resident on the accelerator")
        elif self.config.get("offload_granularity", "model") == "model":
            logger.info("Moving the native MiniMax-H3 transformer to the accelerator")
            self.model.to_cuda()
        elif self.config.get("dit_disk_streaming", False):
            logger.info("MiniMax-H3 diffusers disk offload enabled; prefetching directly into two shared MPS block buffers")
        else:
            logger.info("MiniMax-H3 block offload enabled; keeping source blocks on CPU and using two accelerator buffers")
        if self.config.get("dit_release_block_offload_buffers", False):
            self.model.ensure_block_offload_buffers()
        torch_device_module.synchronize()

    def run_segment(self, segment_idx=0):
        infer_steps = self.scheduler.infer_steps
        start_index = self.scheduler.start_step_index
        end_index = self.scheduler.draft_steps if self.scheduler.draft_steps is not None else infer_steps
        remaining_steps = end_index - start_index
        for step_index in range(start_index, end_index):
            with ProfilingContext4DebugL1(
                "Run Dit every step",
                recorder_mode=GET_RECORDER_MODE(),
                metrics_func=monitor_cli.lightx2v_run_per_step_dit_duration,
                metrics_labels=[step_index + 1, infer_steps],
            ):
                self.check_stop()
                logger.info(f"==> MiniMax-H3 step: {step_index + 1} / {infer_steps}")
                with ProfilingContext4DebugL1("step_pre"):
                    self.scheduler.step_pre(step_index)
                with ProfilingContext4DebugL1("🚀 infer_main"):
                    self.model.infer(self.inputs)
                with ProfilingContext4DebugL1("step_post"):
                    if self.scheduler.draft_steps is not None and step_index == end_index - 1:
                        self.scheduler.project_clean()
                    else:
                        self.scheduler.step_post()
                if self.progress_callback:
                    self.progress_callback(((step_index - start_index + 1) / remaining_steps) * 100, 100)
        if remaining_steps == 0 and self.progress_callback:
            self.progress_callback(100, 100)
        return self.scheduler.video_latents, self.scheduler.audio_latents

    @ProfilingContext4DebugL2("Offload DiT")
    def _offload_transformer(self):
        if not self.config.get("cpu_offload", False):
            return
        if self.model.block_offload:
            if isinstance(self.model.transformer_infer, MiniMaxH3OffloadTransformerInfer):
                self.model.transformer_infer.release_resident_blocks()
            if not self.model.prepost_resident:
                logger.info("Offloading MiniMax-H3 pre/post weights")
                self.model.pre_weight.to_cpu()
                self.model.post_weight.to_cpu()
            if self.config.get("dit_release_block_offload_buffers", False):
                self.model.release_block_offload_buffers()
            elif self._is_mps_low_memory_streaming():
                logger.info("Releasing MiniMax-H3 disk-streaming DiT device block buffers")
                self.model.release_disk_streaming_buffer()
        else:
            logger.info("Offloading MiniMax-H3 transformer before VAE decode")
            self.model.to_cpu()
        torch_device_module.synchronize()
        self.maybe_empty_cache(force=True, collect_garbage=True)

    def set_vae_decode_tile_shape(self):
        if self._vae_decode_tile_shapes:
            resolution = f"{self.request_height}x{self.request_width}"
            default_tile_shape = (
                self.video_vae.tile_sample_min_height,
                self.video_vae.tile_sample_min_width,
            )
            tile_shape = self._vae_decode_tile_shapes.get(resolution, default_tile_shape)
            self.video_vae.set_decode_tile_shape(*tile_shape)
            logger.info(f"MiniMax-H3 Video VAE decode tile shape for {resolution}: {tile_shape[0]}x{tile_shape[1]}")

    def init_video_writer(self, output_path):
        if not output_path or self.input_info.return_result_tensor:
            return
        if os.path.splitext(output_path)[1].lower() != ".mp4":
            raise ValueError(f"MiniMax-H3 AV output uses H.264/AAC; save_result_path must end in .mp4, got {output_path!r}")
        if is_main_process():
            self.video_writer = MiniMaxH3StreamingVideoWriter(
                output_path,
                self.request_num_frames,
                int(self.config.get("fps", FPS)),
                audio_sampling_rate=self.audio_vae.sampling_rate,
                pinned_memory=self.config.get("vae_rgb_pinned_memory", AI_DEVICE == "cuda"),
                video_codec_options=self.config.get("video_codec_options", DEFAULT_X264_OPTIONS),
            )

    @ProfilingContext4DebugL1(
        "Run VAE Decoder",
        recorder_mode=GET_RECORDER_MODE(),
        metrics_func=monitor_cli.lightx2v_run_vae_decode_duration,
        metrics_labels=["MiniMaxH3Runner"],
    )
    def run_vae_decoder(self, video_rows, audio_rows):
        if self.config.get("h3_rocm_wmma", False):
            self.model = None
            self.scheduler.transformer_infer = None
            self.maybe_empty_cache(force=True, collect_garbage=True)
        self._ensure_vae_loaded()
        video_rows = video_rows[self.scheduler.num_condition_video_rows :]
        audio_rows = audio_rows[self.scheduler.num_condition_audio_rows :]
        video_latents = unpatchify_video_tokens(
            video_rows,
            self.scheduler.num_latent_frames,
            self.scheduler.latent_height,
            self.scheduler.latent_width,
            channels=int(self.config.get("in_channels", 24)),
            patch_size=tuple(self.config.get("patch_size", (1, 2, 2))),
        )
        self.set_vae_decode_tile_shape()

        self.init_video_writer(self.input_info.save_result_path)
        # Overlap AAC encoding with the other ranks' video tiles.
        audio = None
        if self.video_writer is not None and self.video_vae.decode_parallel and not self.video_vae.cpu_offload:
            audio = self.decode_output_audio(audio_rows)
            self.video_writer.audio = self._writer_audio(audio)
        with ProfilingContext4DebugL1("Run Video VAE Decoder"):
            video = self.video_vae.decode(video_latents, output_writer=self.video_writer)
        if audio is None and (not self.video_vae.decode_parallel or is_main_process()):
            audio = self.decode_output_audio(audio_rows)
        return video, audio

    def _writer_audio(self, audio):
        return Audio(waveform=audio[0].float().cpu(), sampling_rate=self.audio_vae.sampling_rate)

    @ProfilingContext4DebugL1("Run Audio VAE Decoder")
    def decode_output_audio(self, audio_rows):
        latents = unpack_audio_tokens(audio_rows, self.scheduler.num_audio_latents)
        return self.audio_vae.decode(latents)

    def process_images_after_vae_decoder(self):
        if self.gen_video is not None:
            if self.input_info.return_result_tensor:
                return {
                    "video": self.gen_video.permute(0, 2, 1, 3, 4).contiguous().cpu(),
                    "audio": self.gen_audio.cpu(),
                    "sampling_rate": self.audio_vae.sampling_rate,
                }
            # A runner can finish decoding the entire video before it starts encoding.
            self.init_video_writer(self.input_info.save_result_path)
            if self.video_writer is not None:
                for chunk in self.gen_video.split(FRAMES_PER_CHUNK, dim=2):
                    self.video_writer.write(self.video_vae.rgb_to_uint8(chunk))

        if self.video_writer is not None:
            if self.video_writer.audio is None:
                self.video_writer.audio = self._writer_audio(self.gen_audio)
            with ProfilingContext4DebugL2("Finish Audio-Video Output"):
                self.video_writer.finish()
            logger.info("Video saved to {}", self.video_writer.output_path)
        return {"video": None, "audio": None}

    def run_denoising_window(self):
        should_offload_transformer = self.config.get("cpu_offload", False)
        transformer_offloaded = not should_offload_transformer
        try:
            self._prepare_resampling_source()
            self.init_run()
            try:
                video_rows, audio_rows = self.run_segment(0)
            finally:
                if should_offload_transformer:
                    self._offload_transformer()
                    transformer_offloaded = True

            return self.run_vae_decoder(video_rows, audio_rows)
        finally:
            # ``init_run`` can fail after a partial device transfer. Preserve
            # the original exception while still making a best-effort return
            # of the large transformer to host memory.
            if should_offload_transformer and not transformer_offloaded:
                with suppress(Exception):
                    self._offload_transformer()

    def _run_generation(self):
        self.gen_video, self.gen_audio = self.run_denoising_window()
        return self.process_images_after_vae_decoder()

    @ProfilingContext4DebugL2("Run DiT")
    def run_main(self):
        try:
            return self._run_generation()
        finally:
            try:
                self._release_low_memory_vae()
            finally:
                self.end_run()
                if self.config.get("h3_rocm_wmma", False):
                    self.model = self.video_vae = self.audio_vae = None
                    self.scheduler.transformer_infer = None
                # Decoded FP32 video is large (roughly 1.5 GiB at the default
                # shape). Returned tensors keep their own references/copies;
                # the runner should not retain another request-sized result.
                self.gen_video = None
                self.gen_audio = None
