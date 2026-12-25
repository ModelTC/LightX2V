import os
import time
from contextlib import closing
from math import gcd as _gcd

import torch

from lightx2v.common.request import AudioVideoState, get_input_value
from lightx2v.models.input_encoders.hf.ltx2.model import LTX2TextEncoder
from lightx2v.models.networks.lora_adapter import LoraAdapter
from lightx2v.models.networks.ltx2.media import load_image_conditioning, load_video_conditioning
from lightx2v.models.networks.ltx2.model import LTX2Model
from lightx2v.models.runners.config import align_num_frames
from lightx2v.models.runners.default_runner import DefaultRunner
from lightx2v.models.schedulers.ltx2.scheduler import LTX2Scheduler
from lightx2v.models.video_encoders.hf.ltx2.audio_vae.audio_vae import encode_audio
from lightx2v.models.video_encoders.hf.ltx2.model import LTX2AudioVAE, LTX2Upsampler, LTX2VideoVAE
from lightx2v.models.video_encoders.hf.ltx2.video_vae import TilingConfig, get_video_chunks_number
from lightx2v.server.metrics import monitor_cli
from lightx2v.utils.audio_io import Audio, decode_audio_from_file
from lightx2v.utils.envs import *
from lightx2v.utils.parallel import is_main_process
from lightx2v.utils.profiler import *
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v.utils.video_io import encode_video, mux_audio_from_video
from lightx2v_platform.base.global_var import AI_DEVICE

torch_device_module = getattr(torch, AI_DEVICE)


def _ltx2_resolve_pixel_frame_indices(image_frame_indices, n: int, num_frames: int) -> list[int]:
    if not image_frame_indices:
        if n == 1:
            return [0]
        if num_frames <= 1:
            return [0] * n
        return [round(i * (num_frames - 1) / (n - 1)) for i in range(n)]
    hi = num_frames - 1
    return [max(0, min(hi, int(x))) for x in image_frame_indices]


def _ltx2_resize_video_denoise_mask_for_stage2(mask: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    """Resize stage-1 unpatchified video denoise mask to stage-2 latent spatial size."""
    # mask shape: [1, F, H, W] -> [F, 1, H, W] for 2D interpolation
    m = mask.to(dtype=torch.float32)
    m = m.permute(1, 0, 2, 3)
    m = torch.nn.functional.interpolate(m, size=(target_h, target_w), mode="nearest")
    # back to [1, F, H, W]
    return m.permute(1, 0, 2, 3).contiguous()


@RUNNER_REGISTER("ltx2")
class LTX2Runner(DefaultRunner):
    input_info_state = AudioVideoState

    _WARMUP_SHAPES = ((480, 480), (512, 768))
    _WARMUP_PROMPTS = (
        "Rain falls on a roof.",
        "A slow tracking shot follows rainwater down the side of a quiet mountain cabin. Drops patter against the metal roof, run through a narrow gutter, and fall into a puddle while pine branches sway gently in the background.",
    )
    _UPSAMPLER_WARMUP_SHAPES = ((480, 480), (1024, 1536))
    transformer_model_class = LTX2Model
    text_encoder_class = LTX2TextEncoder
    video_vae_class = LTX2VideoVAE
    audio_vae_class = LTX2AudioVAE
    text_encoder_checkpoint_key = None
    text_encoder_root_key = "gemma_original_ckpt"
    video_vae_checkpoint_key = None
    audio_vae_checkpoint_key = None

    def create_input_info(self, request_data):
        input_info = super().create_input_info(request_data)
        if self.config["model_cls"] != "ltx2_5" and request_data.get("num_frames") is not None:
            num_frames = input_info.num_frames
            if num_frames < 1:
                raise ValueError(f"LTX-2 num_frames must be positive, got {num_frames}")
            temporal_stride = self.config["vae_scale_factors"][0]
            if (num_frames - 1) % temporal_stride != 0:
                input_info.num_frames = align_num_frames(num_frames, temporal_stride)
                logger.warning(f"`num_frames - 1` must be divisible by {temporal_stride}; using {input_info.num_frames} instead of {num_frames}.")
        if input_info.task == "v2av" and "size" not in request_data:
            # Resolve the reference-video size before using the configured fallback.
            input_info.size = []
        return input_info

    def __init__(self, config):
        config.setdefault("fps", 24)
        super().__init__(config)

    @ProfilingContext4DebugL1("Warmup")
    def run_warmup(self):
        if type(self) is not LTX2Runner:
            raise NotImplementedError(f"LTX2 warmup is not supported for {type(self).__name__}")
        if any(task not in ("t2av", "i2av") for task in self.supported_tasks):
            raise NotImplementedError(f"LTX2 warmup does not support tasks: {self.supported_tasks}")
        if self.config.get("lazy_load", False):
            raise NotImplementedError("LTX2 warmup does not support lazy_load")

        for task in self.supported_tasks:
            self._run_warmup(task)
        self._maybe_freeze_gc()

    def _run_warmup(self, task):
        scheduler = self.model.scheduler
        stage1_infer_steps = scheduler.infer_steps
        use_upsampler = bool(self.config.get("use_upsampler"))
        model_offload = self.config.get("cpu_offload", False) and self.config.get("offload_granularity") == "model"
        _, spatial_scale_h, spatial_scale_w = self.config["vae_scale_factors"]
        upsample_scale = 2 if use_upsampler else 1
        stage_count = 2 if use_upsampler else 1
        warmup_shapes = self._UPSAMPLER_WARMUP_SHAPES if use_upsampler else self._WARMUP_SHAPES
        text_encoder_cache = {}
        distilled_sigmas = self.config.get("distilled_sigma_values")
        stage1_sigmas = torch.tensor(distilled_sigmas, dtype=torch.float32, device=AI_DEVICE) if distilled_sigmas is not None else None

        try:
            for warmup_index, (requested_height, requested_width) in enumerate(warmup_shapes):
                height = max(1, requested_height // (spatial_scale_h * upsample_scale)) * spatial_scale_h
                width = max(1, requested_width // (spatial_scale_w * upsample_scale)) * spatial_scale_w
                if use_upsampler:
                    logger.info(f"Warmup: requested {requested_height}x{requested_width}, aligned final {height * 2}x{width * 2} (base stage {height}x{width})")
                elif (height, width) != (requested_height, requested_width):
                    logger.info(f"Warmup: requested {requested_height}x{requested_width}, aligned to {height}x{width}")
                else:
                    logger.info(f"Warmup: {height}x{width}")

                try:
                    self._prepare_warmup_inputs(warmup_index, task, height, width, text_encoder_cache)
                    scheduler.generator = None
                    scheduler.infer_steps = stage1_infer_steps
                    if stage1_sigmas is not None:
                        scheduler.reset_sigmas(stage1_sigmas)
                    self._prepare_scheduler()

                    for stage_index in range(stage_count):
                        if stage_index:
                            self.run_upsampler(v_latent, a_latent, prepare_only=True)
                        # Step 0 matches the first real request; the final step
                        # unpatchifies latents so they can continue to Stage 2/VAE.
                        last_step = scheduler.infer_steps - 1
                        step_indices = (0,) if last_step == 0 else (0, last_step)
                        for step_index in step_indices:
                            scheduler.step_pre(step_index=step_index)
                            self.model.infer(self.inputs)
                            scheduler.step_post()
                        v_latent = scheduler.video_latent_state.latent
                        a_latent = scheduler.audio_latent_state.latent

                    video, audio = self.run_vae_decoder(v_latent, a_latent)
                    del audio
                    # Video decoding is lazy; consuming it is what actually warms the VAE.
                    for decoded_chunk in video:
                        del decoded_chunk
                    torch_device_module.synchronize()
                finally:
                    v_latent = a_latent = video = None
                    if model_offload:
                        self.model.to_cpu()
                    self.clear_warmup_state()
        finally:
            scheduler.infer_steps = stage1_infer_steps

        logger.info("[Warmup] Warmup completed")

    def _prepare_warmup_inputs(self, warmup_index, task, height, width, text_encoder_cache):
        input_cls = self.get_input_info_type(task)
        self.input_info = input_cls(
            task=task,
            seed=0,
            prompt=self._WARMUP_PROMPTS[warmup_index],
            negative_prompt=" " if self.config.get("enable_cfg", False) else "",
            size=[height, width],
            num_frames=get_input_value(self.config, "num_frames"),
        )
        self.input_info.video_latent_shape, self.input_info.audio_latent_shape = self.get_latent_shape_with_target_hw()
        self._reset_conditioning()

        prompt = self.input_info.prompt
        if prompt not in text_encoder_cache:
            text_encoder_cache[prompt] = self.run_text_encoder(self.input_info)

        if task == "i2av":
            latent_shape = self.input_info.video_latent_shape
            dtype = GET_DTYPE()
            image = torch.zeros((1, 3, 1, height, width), dtype=dtype, device=AI_DEVICE)
            with torch.no_grad():
                encoded_latent = self.video_vae.encode(image).squeeze(0)

            self.initial_video_latent = torch.zeros(latent_shape, dtype=dtype, device=AI_DEVICE)
            self.initial_video_latent[:, :1] = encoded_latent
            self.video_denoise_mask = torch.ones((1, *latent_shape[1:]), dtype=torch.float32, device=AI_DEVICE)
            self.video_denoise_mask[:, 0] = 0

        self.inputs = {"text_encoder_output": text_encoder_cache[prompt]}

    def clear_warmup_state(self):
        self.model.scheduler.clear()
        self._reset_conditioning()
        self.input_info = None
        self.__dict__.pop("inputs", None)

    def run_input_encoder(self):
        self._reset_conditioning()
        if self.input_info.task != "t2av":
            self._validate_i2av_input_fields()
        encoder = {
            "t2av": self._run_input_encoder_local_t2av,
            "i2av": self._run_input_encoder_local_i2av,
            "ltx2_s2v": self._run_input_encoder_local_ltx2_s2v,
            "v2av": self._run_input_encoder_local_v2av,
        }[self.input_info.task]
        return encoder()

    def init_scheduler(self):
        self.scheduler = LTX2Scheduler(self.config)

    @ProfilingContext4DebugL2("Load models")
    def load_model(self):
        self.model = self.load_transformer()
        self.text_encoders = self.load_text_encoder()
        self.video_vae, self.audio_vae = self.load_vae()
        if self.config.get("use_upsampler", False):
            self.upsampler = self.load_upsampler()

    def load_transformer(self):
        ltx2_model_kwargs = {
            "model_path": self.config["model_path"],
            "config": self.config,
            "device": self.init_device,
        }
        model = self.transformer_model_class(**ltx2_model_kwargs)
        lora_configs = self.config.get("lora_configs")
        if lora_configs:
            # The shared loader strips one leading namespace, including "model.".
            lora_adapter = LoraAdapter(model, key_mapping_rules=[(r"^(?:(?:model\.)?diffusion_model\.)?", "model.diffusion_model.")])
            lora_adapter.apply_lora(lora_configs)
        return model

    def load_upsampler(self):
        if self.config.get("upsampler_original_ckpt", None) is not None:
            ckpt_path = self.config["upsampler_original_ckpt"]
        else:
            ckpt_path = os.path.join(self.config["model_path"], "latent_upsampler")

        upsampler = LTX2Upsampler(
            checkpoint_path=ckpt_path,
            device=self.init_device,
            dtype=GET_DTYPE(),
            cpu_offload=self.config.get("cpu_offload", False),
        )
        return upsampler

    def _component_checkpoint_path(self):
        if self.config.get("dit_original_ckpt") is not None:
            return self.config["dit_original_ckpt"]
        if self.config.get("dit_quantized_ckpt") is not None:
            return self.config["dit_quantized_ckpt"]
        return os.path.join(self.config["model_path"], "transformer")

    def _checkpoint_path_for(self, config_key):
        if config_key and self.config.get(config_key) is not None:
            return self.config[config_key]
        return self._component_checkpoint_path()

    def _video_vae_extra_kwargs(self):
        return {}

    def load_text_encoder(self):
        # offload config
        text_encoder_offload = self.config.get("gemma_cpu_offload", self.config.get("cpu_offload", False))
        if text_encoder_offload:
            text_encoder_device = torch.device("cpu")
        else:
            text_encoder_device = torch.device(AI_DEVICE)

        ckpt_path = self._checkpoint_path_for(self.text_encoder_checkpoint_key)
        gemma_ckpt = self.config.get(self.text_encoder_root_key, self.config["model_path"])

        text_encoder = self.text_encoder_class(
            checkpoint_path=ckpt_path,
            gemma_root=gemma_ckpt,
            device=text_encoder_device,
            dtype=GET_DTYPE(),
            cpu_offload=text_encoder_offload,
            gemma_attn_implementation=self.config.get("gemma_attn_implementation"),
            offload_granularity=self.config.get("gemma_offload_granularity", "model"),
        )

        # Apply LoRA to text encoder if configured
        lora_configs = self.config.get("lora_configs")
        if lora_configs:
            text_encoder.apply_lora(lora_configs)

        text_encoders = [text_encoder]
        return text_encoders

    def load_vae(self):
        """Load video and audio VAE decoders."""
        # offload config
        vae_offload = self.config.get("vae_cpu_offload", self.config.get("cpu_offload", False))
        if vae_offload:
            vae_device = torch.device("cpu")
        else:
            vae_device = torch.device(AI_DEVICE)

        # Video VAE
        video_vae = self.video_vae_class(
            checkpoint_path=self._checkpoint_path_for(self.video_vae_checkpoint_key),
            device=vae_device,
            dtype=GET_DTYPE(),
            load_encoder=True,
            use_tiling=self.config.get("use_tiling_vae", False),
            cpu_offload=vae_offload,
            **self._video_vae_extra_kwargs(),
        )

        # Audio VAE
        audio_vae = self.audio_vae_class(
            checkpoint_path=self._checkpoint_path_for(self.audio_vae_checkpoint_key),
            device=vae_device,
            dtype=GET_DTYPE(),
            cpu_offload=vae_offload,
        )

        return video_vae, audio_vae

    def get_latent_shape_with_target_hw(self):
        if self.input_info.size:
            target_height = self.input_info.size[0]
            target_width = self.input_info.size[1]
        else:
            if self.config.get("use_upsampler", False):
                target_height = get_input_value(self.config, "size")[0] // 2
                target_width = get_input_value(self.config, "size")[1] // 2
            else:
                target_height = get_input_value(self.config, "size")[0]
                target_width = get_input_value(self.config, "size")[1]
            self.input_info.size = [target_height, target_width]

        num_frames = self.input_info.num_frames or get_input_value(self.config, "num_frames")
        video_latent_shape = (
            self.config.get("num_channels_latents", 128),
            (num_frames - 1) // self.config["vae_scale_factors"][0] + 1,
            int(target_height) // self.config["vae_scale_factors"][1],
            int(target_width) // self.config["vae_scale_factors"][2],
        )

        duration = float(num_frames) / float(self.config["fps"])
        latents_per_second = float(self.config["audio_sampling_rate"]) / float(self.config["audio_hop_length"]) / float(self.config["audio_scale_factor"])
        audio_frames = round(duration * latents_per_second)

        audio_latent_shape = (
            8,
            audio_frames,
            self.config["audio_mel_bins"],
        )

        return video_latent_shape, audio_latent_shape

    def prepare_stage1_size(self):
        """Convert the requested final size to the first-stage size."""
        if self.config.get("use_upsampler", False):
            height, width = self.input_info.size
            self.input_info.size = [height // 2, width // 2]

    def _reset_conditioning(self):
        """Clear request-specific inputs before encoding a new task."""
        self.initial_video_latent = None
        self.video_denoise_mask = None
        self._i2av_first_frame_path = None
        self._i2av_guiding_keyframes = []
        self._ref_video_latent = None
        self.initial_audio_latent = None
        self.audio_denoise_mask = None
        self._ltx2_s2v_mux_audio = None

    @ProfilingContext4DebugL2("Run Encoders")
    def _run_input_encoder_local_t2av(self):
        self.prepare_stage1_size()
        self.input_info.video_latent_shape, self.input_info.audio_latent_shape = self.get_latent_shape_with_target_hw()  # Important: set latent_shape in input_info
        text_encoder_output = self.run_text_encoder(self.input_info)
        self.maybe_empty_cache()
        return {
            "text_encoder_output": text_encoder_output,
            "image_encoder_output": None,
        }

    def _validate_i2av_input_fields(self) -> None:
        info = self.input_info
        n = len(info.image_path)
        if n and len(info.image_strength) not in (1, n):
            raise ValueError(f"i2av image_strength: need 1 or {n} values, got {len(info.image_strength)}")
        if info.image_frame_indices and len(info.image_frame_indices) != n:
            raise ValueError(f"i2av image_frame_indices: need {n} indices, got {len(info.image_frame_indices)}")

    @ProfilingContext4DebugL2("Run Encoders")
    def _run_input_encoder_local_i2av(self):
        self.prepare_stage1_size()
        self.input_info.video_latent_shape, self.input_info.audio_latent_shape = self.get_latent_shape_with_target_hw()
        text_encoder_output = self.run_text_encoder(self.input_info)
        self.video_denoise_mask, self.initial_video_latent = self.run_vae_encoder()
        self.maybe_empty_cache()

        return {
            "text_encoder_output": text_encoder_output,
        }

    def _get_ref_downscale_factor(self) -> float:
        """Read IC-LoRA reference-video downscale factor.

        Priority: config["ref_downscale_factor"] > 1.0 (i.e. same resolution as the generated video).
        """
        v = self.config.get("ref_downscale_factor", 1.0)
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = 1.0
        return v if v > 0 else 1.0

    @staticmethod
    def _probe_video_hw(path: str) -> tuple[int, int] | None:
        """
        Return (height, width) of the first video stream in ``path``, or None.
        """
        if not path or not os.path.exists(path):
            return None
        try:
            import av  # noqa: PLC0415 - lazy import; PyAV is already required.

            with av.open(path) as container:
                for stream in container.streams:
                    if stream.type == "video":
                        h = int(stream.codec_context.height or 0)
                        w = int(stream.codec_context.width or 0)
                        if h > 0 and w > 0:
                            return h, w
        except Exception as e:  # noqa: BLE001 - probing must never break inference.
            logger.warning(f"  ⚠ Could not probe pose-video resolution from {path!r}: {e}")
        return None

    def _override_size_from_ref_video(self) -> None:
        """v2av: set ``input_info.size`` from the source control video.

        Skip if ``size`` already set. Base H/W = final//2 when upsampler else final;
        snap to VAE grid (spatial 32) vs ``ref_downscale_factor``. Probe/config miss → no-op.
        """
        if self.input_info.size:
            return

        ref_path = (self.input_info.video_path or "").strip()
        hw = self._probe_video_hw(ref_path)
        if hw is None:
            return
        final_h, final_w = hw

        use_upsampler = bool(self.config.get("use_upsampler", False))
        base_h = final_h // 2 if use_upsampler else final_h
        base_w = final_w // 2 if use_upsampler else final_w

        vae_spatial_scale = 32
        ref_factor = self._get_ref_downscale_factor()
        base_div = int(round(vae_spatial_scale / max(ref_factor, 1e-6)))
        if base_div % vae_spatial_scale != 0:
            base_div = base_div * vae_spatial_scale // _gcd(base_div, vae_spatial_scale)

        def _snap_nearest(x: int, d: int) -> int:
            return max(d, ((int(x) + d // 2) // d) * d)

        base_h = _snap_nearest(base_h, base_div)
        base_w = _snap_nearest(base_w, base_div)

        old_h, old_w = (int(value or 0) for value in get_input_value(self.config, "size", (0, 0)))
        eff_final_h = base_h * 2 if use_upsampler else base_h
        eff_final_w = base_w * 2 if use_upsampler else base_w
        logger.info(
            f"  ↪ v2av: output size from control video "
            f"(config {old_w}x{old_h} → final {eff_final_w}x{eff_final_h}, "
            f"base-gen {base_w}x{base_h}, base_div={base_div}, "
            f"ref_downscale_factor={ref_factor}, use_upsampler={use_upsampler})."
        )
        self.input_info.size = [eff_final_h, eff_final_w]

    @ProfilingContext4DebugL2("Run Encoders")
    def _run_input_encoder_local_v2av(self):
        """
        LTX-2.3 IC-LoRA video-to-audio-video.
        """
        self._override_size_from_ref_video()
        if not self.input_info.size:
            self.input_info.size = get_input_value(self.config, "size")
        self.prepare_stage1_size()

        # Reference/control video → pixel tensor, then align temporal length with
        # the clip (official-style: decode up to ``num_frames`` cap, actual length
        # follows the shorter of cap vs. on-disk frames). Only then derive
        # ``num_frames`` / latent shapes so audio and denoising match.
        ref_path = (self.input_info.video_path or "").strip()
        if not ref_path:
            raise ValueError("v2av requires a non-empty video_path (pre-processed control / reference video).")

        ref_downscale_factor = self._get_ref_downscale_factor()
        target_h = self.input_info.size[0]
        target_w = self.input_info.size[1]
        ref_h = max(int(round(target_h * ref_downscale_factor)), 1)
        ref_w = max(int(round(target_w * ref_downscale_factor)), 1)
        ref_h = ref_h - (ref_h % 2)
        ref_w = ref_w - (ref_w % 2)

        length_cap = int(self.input_info.num_frames or get_input_value(self.config, "num_frames", 1))
        ref_extra = getattr(self.input_info, "reference_video_frame_cap", None)
        if ref_extra and int(ref_extra) > 0:
            read_cap = min(length_cap, int(ref_extra))
        else:
            read_cap = length_cap

        logger.info(f"  🎞️  Loading reference video: {ref_path} resize=({ref_w}x{ref_h}) read_cap={read_cap} (max_output_frames cap) ref_downscale_factor={ref_downscale_factor}")

        ref_pixels = load_video_conditioning(
            video_path=ref_path,
            height=ref_h,
            width=ref_w,
            frame_cap=read_cap,
            dtype=GET_DTYPE(),
            device=AI_DEVICE,
        )
        if ref_pixels is None:
            raise ValueError(f"v2av: failed to decode reference video from {ref_path!r}.")

        ref_T = ref_pixels.shape[2]
        snapped_T = max(((ref_T - 1) // 8) * 8 + 1, 1)
        if snapped_T != ref_T:
            logger.info(f"  ↪ Reference video has {ref_T} decoded frame(s); trimming to {snapped_T} for LTX-2.3 VAE (pixel length must be 1 + 8k).")
            ref_pixels = ref_pixels[:, :, :snapped_T]
        if ref_pixels.shape[2] < 1:
            raise ValueError(f"v2av: reference video {ref_path!r} produced no usable frames (decoded {ref_T}, snapped to {snapped_T}).")

        if snapped_T != length_cap:
            logger.info(f"  ↪ v2av: setting num_frames={snapped_T} from reference (decoded {ref_T} frame(s) within read_cap={read_cap}; configured max was {length_cap}).")
        # Config is a LockableDict and is locked after init_modules; only mutate input_info.
        self.input_info.num_frames = snapped_T

        self.input_info.video_latent_shape, self.input_info.audio_latent_shape = self.get_latent_shape_with_target_hw()

        # Reference VAE encode before the text encoder: long clips at full resolution
        # can take many minutes on one forward; doing this first avoids looking
        # "stuck" right after Run Text Encoder in the logs.
        b, c, t, h, w = ref_pixels.shape
        logger.info(
            f"  ⏳ VAE-encoding reference video (single forward, often minutes for long 1080p clips): pixels BCHW=({b},{c},{t},{h},{w}), cpu_offload={getattr(self.video_vae, 'cpu_offload', False)}"
        )
        t0 = time.perf_counter()
        with torch.no_grad():
            ref_latent = self.video_vae.encode(ref_pixels)
        if ref_latent.dim() == 5:
            ref_latent = ref_latent.squeeze(0)
        logger.info(f"  ✓ Reference VAE encode finished in {time.perf_counter() - t0:.1f}s → latent {tuple(ref_latent.shape)}")

        text_encoder_output = self.run_text_encoder(self.input_info)

        # Optional image conditioning (character image / keyframes).
        if self.input_info.image_path:
            self.video_denoise_mask, self.initial_video_latent = self.run_vae_encoder()

        ref_strength = float(
            getattr(self.input_info, "reference_video_strength", None)
            if getattr(self.input_info, "reference_video_strength", None) is not None
            else get_input_value(self.config, "reference_video_strength", 1.0)
        )
        ref_strength = max(0.0, min(1.0, ref_strength))

        self._ref_video_latent = (ref_latent, ref_strength, ref_downscale_factor)
        logger.info(f"  ✓ Reference IC-LoRA latent ready (strength={ref_strength}, ref_downscale_factor={ref_downscale_factor})")

        self.maybe_empty_cache()
        return {
            "text_encoder_output": text_encoder_output,
        }

    @ProfilingContext4DebugL2("Run Encoders")
    def _run_input_encoder_local_ltx2_s2v(self):
        """Reference audio (frozen in latent) + optional reference images; mux original waveform when saving."""
        self.prepare_stage1_size()
        self.input_info.video_latent_shape, self.input_info.audio_latent_shape = self.get_latent_shape_with_target_hw()

        audio_path = (self.input_info.audio_path or "").strip()
        if not audio_path:
            raise ValueError("ltx2_s2v requires a non-empty audio_path.")

        num_frames = self.input_info.num_frames or get_input_value(self.config, "num_frames", 1)
        fps = float(self.config["fps"])
        max_duration = num_frames / fps

        decoded = decode_audio_from_file(audio_path, max_duration=max_duration)
        if decoded is None:
            raise ValueError(f"ltx2_s2v: failed to decode audio from {audio_path!r}.")
        waveform = decoded.waveform
        if waveform.shape[0] == 1:
            waveform = waveform.expand(2, -1).contiguous()
        elif waveform.shape[0] > 2:
            waveform = waveform[:2].contiguous()
        self._ltx2_s2v_mux_audio = Audio(waveform, decoded.sampling_rate)

        with torch.no_grad(), self.audio_vae.active_encoder() as encoder:
            encoded = encode_audio(
                Audio(waveform.unsqueeze(0), decoded.sampling_rate),
                encoder,
                use_real_mel_spectrogram=self.config.get("use_real_mel_spectrogram", False),
            )
        if encoded.dim() == 4:
            encoded = encoded.squeeze(0)

        _, f_audio, mel_bins = self.input_info.audio_latent_shape
        t_enc = encoded.shape[1]
        if t_enc < f_audio:
            pad = f_audio - t_enc
            z = torch.zeros(
                encoded.shape[0],
                pad,
                encoded.shape[2],
                device=encoded.device,
                dtype=encoded.dtype,
            )
            encoded = torch.cat([encoded, z], dim=1)
        elif t_enc > f_audio:
            encoded = encoded[:, :f_audio, :]

        self.initial_audio_latent = encoded.to(dtype=GET_DTYPE(), device=AI_DEVICE)
        self.audio_denoise_mask = torch.zeros(
            1,
            f_audio,
            mel_bins,
            dtype=torch.float32,
            device=AI_DEVICE,
        )

        text_encoder_output = self.run_text_encoder(self.input_info)

        if self.input_info.image_path:
            self.video_denoise_mask, self.initial_video_latent = self.run_vae_encoder()

        self.maybe_empty_cache()
        return {
            "text_encoder_output": text_encoder_output,
        }

    def _encode_conditioning_image(self, path):
        height, width = self.input_info.size
        image = load_image_conditioning(
            image_path=path,
            height=height,
            width=width,
            dtype=GET_DTYPE(),
            device=AI_DEVICE,
            crf=int(self.config.get("image_conditioning_crf", 33)),
        )
        with torch.no_grad():
            return self.video_vae.encode(image).squeeze(0)

    @ProfilingContext4DebugL1(
        "Run VAE Encoder",
        recorder_mode=GET_RECORDER_MODE(),
        metrics_func=monitor_cli.lightx2v_run_vae_encoder_image_duration,
        metrics_labels=["LTX2Runner"],
    )
    def run_vae_encoder(self):
        """Set the first-frame latent and defer other keyframes to scheduler setup."""
        shape = self.input_info.video_latent_shape
        video_denoise_mask = torch.ones((1, *shape[1:]), dtype=torch.float32, device=AI_DEVICE)
        initial_video_latent = torch.zeros(shape, dtype=GET_DTYPE(), device=AI_DEVICE)

        image_paths = self.input_info.image_path
        n = len(image_paths)
        if n == 0:
            logger.warning("i2av: image_path is empty, skipping image conditioning")
            return video_denoise_mask, initial_video_latent

        num_frames = self.input_info.num_frames or get_input_value(self.config, "num_frames", 1)
        strengths = [float(value) for value in self.input_info.image_strength]
        if len(strengths) == 1:
            strengths = strengths * n
        pixel_frame_indices = _ltx2_resolve_pixel_frame_indices(self.input_info.image_frame_indices, n, num_frames)

        for path, pixel_idx, strength in zip(image_paths, pixel_frame_indices, strengths):
            if pixel_idx != 0:
                self._i2av_guiding_keyframes.append((path, pixel_idx, strength))
                continue
            self._i2av_first_frame_path = path
            initial_video_latent[:, :1] = self._encode_conditioning_image(path)
            video_denoise_mask[:, 0] = 1.0 - strength

        return video_denoise_mask, initial_video_latent

    def _build_i2av_video_clean_latent(self, base_latent):
        """Replace stage-2 frame zero with a final-resolution VAE encoding."""
        if self._i2av_first_frame_path is None:
            return None

        encoded = self._encode_conditioning_image(self._i2av_first_frame_path)
        clean_latent = base_latent.clone()
        if encoded.shape != clean_latent[:, :1].shape:
            raise ValueError(f"Stage-2 frame-zero conditioning shape must match the upsampled latent: {tuple(encoded.shape)} != {tuple(clean_latent[:, :1].shape)}")
        clean_latent[:, :1] = encoded
        return clean_latent

    @ProfilingContext4DebugL1(
        "Run Text Encoder",
        recorder_mode=GET_RECORDER_MODE(),
        metrics_func=monitor_cli.lightx2v_run_text_encode_duration,
        metrics_labels=["WanRunner"],
    )
    def run_text_encoder(self, input_info):
        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            self.text_encoders = self.load_text_encoder()

        prompt = input_info.prompt
        neg_prompt = input_info.negative_prompt if self.scheduler.needs_negative_prompt else None

        v_context_p, a_context_p, v_context_n, a_context_n = self.text_encoders[0].infer(
            prompt=prompt,
            negative_prompt=neg_prompt,
        )
        text_encoder_output = {
            "v_context_p": v_context_p,
            "a_context_p": a_context_p,
            "v_context_n": v_context_n,
            "a_context_n": a_context_n,
        }

        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            del self.text_encoders[0]
            self.maybe_empty_cache()

        return text_encoder_output

    @ProfilingContext4DebugL1(
        "Run VAE Decoder",
        recorder_mode=GET_RECORDER_MODE(),
        metrics_func=monitor_cli.lightx2v_run_vae_decode_duration,
        metrics_labels=["LTX2Runner"],
    )
    def run_vae_decoder(self, v_latent, a_latent):
        """Decode video and audio latents to frames and waveform."""
        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            self.video_vae, self.audio_vae = self.load_vae()

        # Decode video latents (returns iterator)
        video = self.video_vae.decode(
            v_latent.unsqueeze(0).to(GET_DTYPE()),
            generator=self.model.scheduler.generator,
        )
        # S2V keeps the conditioning audio and skips the audio decoder and vocoder.
        if self.input_info.task == "ltx2_s2v":
            audio = self._ltx2_s2v_mux_audio
        else:
            audio = self.audio_vae.decode(a_latent.unsqueeze(0).to(GET_DTYPE()))

        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            del self.video_vae
            del self.audio_vae
            self.maybe_empty_cache()

        return video, audio

    def run_upsampler(self, v_latent, a_latent, prepare_only=False):
        """Run Stage 2: Upsampling and high-resolution refinement.

        This method handles the upsampling and scheduler preparation, then delegates
        the denoising loop to run_segment to reduce code duplication.

        Warmup uses ``prepare_only`` and runs selected denoising steps itself.
        """
        logger.info("🚀 Starting Stage 2: Upsampling and high-resolution refinement")

        upsample_distilled_sigmas = torch.tensor(self.config.get("distilled_sigma_values_upsample"), dtype=torch.float32, device=AI_DEVICE)
        self.model.scheduler.reset_sigmas(upsample_distilled_sigmas)
        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            self.upsampler = self.load_upsampler()

        upsampled_v_latent = self.upsampler.upsample(v_latent, self.video_vae.encoder).squeeze(0)
        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            del self.upsampler
            self.maybe_empty_cache()

        self.input_info.size = [self.input_info.size[0] * 2, self.input_info.size[1] * 2]
        self.input_info.video_latent_shape, self.input_info.audio_latent_shape = self.get_latent_shape_with_target_hw()
        _, _, stage2_h, stage2_w = self.input_info.video_latent_shape
        stage2_video_denoise_mask = None
        if self.video_denoise_mask is not None:
            stage2_video_denoise_mask = _ltx2_resize_video_denoise_mask_for_stage2(self.video_denoise_mask, stage2_h, stage2_w)

        # IC-LoRA reference tokens only belong to stage 1.
        self._ref_video_latent = None
        self._prepare_scheduler(
            initial_video_latent=upsampled_v_latent,
            clean_video_latent=self._build_i2av_video_clean_latent(upsampled_v_latent),
            initial_audio_latent=a_latent,
            video_denoise_mask=stage2_video_denoise_mask,
            noise_scale=upsample_distilled_sigmas[0].item(),
        )
        if prepare_only:
            return None

        # Delegate denoising loop to run_segment with stage_name for logging
        logger.info(f"🔄 Stage 2 - Running {self.model.scheduler.infer_steps} denoising steps")
        v_latent, a_latent = self.run_segment(segment_idx=None, stage_name="Stage 2", cleanup_inputs=True)

        logger.info("✅ Stage 2 completed")
        return v_latent, a_latent

    def _prepare_scheduler(
        self,
        *,
        initial_video_latent=None,
        clean_video_latent=None,
        initial_audio_latent=None,
        video_denoise_mask=None,
        noise_scale=None,
    ):
        """Stage 2 supplies its own video conditioning at the upsampled resolution."""
        prepare_kwargs = {
            "seed": self.input_info.seed,
            "video_latent_shape": self.input_info.video_latent_shape,
            "audio_latent_shape": self.input_info.audio_latent_shape,
        }
        if initial_video_latent is not None:
            prepare_kwargs["initial_video_latent"] = initial_video_latent
        else:
            clean_video_latent = self.initial_video_latent
            video_denoise_mask = self.video_denoise_mask

        if clean_video_latent is not None:
            prepare_kwargs["clean_video_latent"] = clean_video_latent
        if video_denoise_mask is not None:
            prepare_kwargs["video_denoise_mask"] = video_denoise_mask
        if initial_audio_latent is None:
            initial_audio_latent = self.initial_audio_latent
        if initial_audio_latent is not None:
            prepare_kwargs["initial_audio_latent"] = initial_audio_latent
        if self.audio_denoise_mask is not None:
            prepare_kwargs["audio_denoise_mask"] = self.audio_denoise_mask
        if noise_scale is not None:
            prepare_kwargs["noise_scale"] = noise_scale

        if self._i2av_guiding_keyframes:
            # Each stage needs keyframes encoded at its own resolution.
            prepare_kwargs["video_guiding_latents"] = [(self._encode_conditioning_image(path), index, strength) for path, index, strength in self._i2av_guiding_keyframes]
        if self._ref_video_latent is not None:
            prepare_kwargs["reference_video_latent"] = self._ref_video_latent

        self.model.scheduler.prepare(**prepare_kwargs)

    def init_run(self):
        self.gen_video_final = None
        self.get_video_segment_num()

        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            self.model = self.load_transformer()
            self.model.set_scheduler(self.scheduler)

        if self.config.get("distilled_sigma_values") is not None:
            stage1_sigmas = torch.tensor(self.config["distilled_sigma_values"], dtype=torch.float32, device=AI_DEVICE)
            self.model.scheduler.reset_sigmas(stage1_sigmas)

        # Image conditioning (if any) is already prepared in run_input_encoder
        # and stored in self.video_denoise_mask and self.initial_video_latent
        self._prepare_scheduler()

    @ProfilingContext4DebugL2("Run DiT")
    def run_main(self):
        self.init_run()
        for segment_idx in range(self.video_segment_num):
            logger.info(f"🔄 start segment {segment_idx + 1}/{self.video_segment_num}")
            with ProfilingContext4DebugL1(
                f"segment end2end {segment_idx + 1}/{self.video_segment_num}",
                recorder_mode=GET_RECORDER_MODE(),
                metrics_func=monitor_cli.lightx2v_run_segments_end2end_duration,
                metrics_labels=["DefaultRunner"],
            ):
                self.check_stop()
                # 1. default do nothing
                self.init_run_segment(segment_idx)
                # 2. main inference loop
                v_latent, a_latent = self.run_segment(segment_idx)

                ## upsample latent
                if self.config.get("use_upsampler", False):
                    v_latent, a_latent = self.run_upsampler(v_latent, a_latent)
                # 3. vae decoder
                self.gen_video, self.gen_audio = self.run_vae_decoder(v_latent, a_latent)

                # 4. default do nothing
                self.end_run_segment(segment_idx)
        gen_video_final = self.process_images_after_vae_decoder()
        self.end_run()
        return gen_video_final

    def end_run_segment(self, segment_idx=None):
        self.gen_video_final = self.gen_video
        self.gen_audio_final = self.gen_audio

    def process_images_after_vae_decoder(self):
        if self.input_info.return_result_tensor:
            return {"video": self.gen_video_final, "audio": self.gen_audio_final}
        elif self.input_info.save_result_path is not None:
            if is_main_process():
                logger.info(f"🎬 Start to save video 🎬")
                out_path = self.input_info.save_result_path
                num_frames = self.input_info.num_frames or get_input_value(self.config, "num_frames")
                tiling = TilingConfig.default() if self.config.get("use_tiling_vae", False) else None
                with closing(self.gen_video_final) as video:
                    encode_video(
                        video=video,
                        fps=self.config["fps"],
                        audio=self.gen_audio_final,
                        output_path=out_path,
                        video_chunks_number=get_video_chunks_number(num_frames, tiling),
                    )

                mux_src = (getattr(self.input_info, "mux_audio_video_path", None) or "").strip()
                if self.input_info.task == "v2av" and mux_src:
                    muxed = mux_audio_from_video(mux_src, out_path)
                    if muxed:
                        logger.info(f"Audio muxed from --mux_audio_video_path: {mux_src}")
                    else:
                        logger.warning("v2av: --mux_audio_video_path was set but mux failed or source had no audio; output keeps audio from generation only.")

                logger.info(f"✅ Video saved successfully to: {out_path} ✅")
            return {"video": None}

    def run_segment(self, segment_idx=0, stage_name=None, cleanup_inputs=None):
        """
        Run denoising loop for a segment.

        Args:
            segment_idx: Segment index (0-based). Use None for upsampler stage.
            stage_name: Optional stage name for logging (e.g., "Stage 2"). If None, uses default logging.
            cleanup_inputs: Whether to cleanup inputs after completion. If None, uses default logic:
                - For upsampler (segment_idx=None): always cleanup
                - For regular segments: cleanup only if last segment and not using upsampler
        """
        infer_steps = self.model.scheduler.infer_steps

        # Determine cleanup behavior
        if cleanup_inputs is None:
            # Default logic: cleanup only for last segment when not using upsampler
            cleanup_inputs = not self.config.get("use_upsampler", False) and segment_idx is not None and segment_idx == self.video_segment_num - 1
        elif cleanup_inputs is True and segment_idx is None:
            # Explicit cleanup for upsampler stage
            cleanup_inputs = True

        for step_index in range(infer_steps):
            # only for single segment, check stop signal every step
            with ProfilingContext4DebugL1(
                f"Run Dit every step",
                recorder_mode=GET_RECORDER_MODE(),
                metrics_func=monitor_cli.lightx2v_run_per_step_dit_duration,
                metrics_labels=[step_index + 1, infer_steps],
            ):
                if self.video_segment_num == 1:
                    self.check_stop()

                # Use stage_name for logging if provided, otherwise use default
                if stage_name:
                    logger.info(f"==> {stage_name} step_index: {step_index + 1} / {infer_steps}")
                else:
                    logger.info(f"==> step_index: {step_index + 1} / {infer_steps}")

                with ProfilingContext4DebugL1("step_pre"):
                    self.model.scheduler.step_pre(step_index=step_index)

                with ProfilingContext4DebugL1("🚀 infer_main"):
                    self.model.infer(self.inputs)

                with ProfilingContext4DebugL1("step_post"):
                    self.model.scheduler.step_post()

                # Progress callback only for regular segments (not upsampler)
                if self.progress_callback and segment_idx is not None:
                    current_step = segment_idx * infer_steps + step_index + 1
                    total_all_steps = self.video_segment_num * infer_steps
                    self.progress_callback((current_step / total_all_steps) * 100, 100)

        # Cleanup inputs if needed
        if cleanup_inputs:
            del self.inputs
            self.maybe_empty_cache()

        return self.model.scheduler.video_latent_state.latent, self.model.scheduler.audio_latent_state.latent
