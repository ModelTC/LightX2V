import os

import numpy as np
import torch
import torch.distributed as dist
import torchvision.transforms.functional as TF
from PIL import Image
from loguru import logger

try:
    from scipy.interpolate import interp1d  # type: ignore
    from scipy.spatial.transform import Rotation, Slerp  # type: ignore
except ImportError:
    interp1d = None
    Rotation = None
    Slerp = None

from lightx2v.disagg.disagg_mixin import DisaggMixin
from lightx2v.models.input_encoders.hf.wan.t5.model import T5EncoderModel
from lightx2v.models.input_encoders.hf.wan.xlm_roberta.model import CLIPModel
from lightx2v.models.networks.lora_adapter import LoraAdapter
from lightx2v.models.networks.wan.conditioning import has_image_context
from lightx2v.models.networks.wan.distill_model import WanDistillModel
from lightx2v.models.networks.wan.infer.offload.transformer_infer import WanOffloadTransformerInfer
from lightx2v.models.networks.wan.infer.utils import image_latent_size
from lightx2v.models.networks.wan.lingbot_model import WanLingbotModel
from lightx2v.models.networks.wan.model import WanModel
from lightx2v.models.runners.config import align_num_frames
from lightx2v.models.runners.default_runner import DefaultRunner
from lightx2v.models.runners.wan.config import find_torch_model_path, resolve_moe_paths
from lightx2v.models.runners.wan.request_spec import has_fixed_num_frames
from lightx2v.models.schedulers.wan.scheduler_factory import create_wan_scheduler, get_wan_distill_method
from lightx2v.models.video_encoders.hf.wan.vae import WanVAE
from lightx2v.models.video_encoders.hf.wan.vae_2_2 import Wan2_2_VAE
from lightx2v.models.video_encoders.hf.wan.vae_tiny import Wan2_2_VAE_tiny, WanVAE_tiny
from lightx2v.server.metrics import monitor_cli
from lightx2v.utils.envs import DTYPE_MAP, GET_DTYPE, GET_RECORDER_MODE
from lightx2v.utils.parallel import is_main_process
from lightx2v.utils.profiler import ProfilingContext4DebugL1, ProfilingContext4DebugL2
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v_platform.base.global_var import AI_DEVICE

torch_device_module = getattr(torch, AI_DEVICE)


def build_wan_model_with_lora(wan_module, config, model_kwargs, lora_configs, model_type="high_noise_model"):
    if model_type in ["high_noise_model", "low_noise_model"]:
        lora_configs = [lora_config for lora_config in lora_configs if lora_config["name"] == model_type]
    if not lora_configs:
        return wan_module(**model_kwargs)

    if config.get("lora_mode", "merge") == "separate":
        model_kwargs["lora_path"] = lora_configs[0]["path"]
        model_kwargs["lora_strength"] = lora_configs[0]["strength"]
        model = wan_module(**model_kwargs)
    else:
        assert not config.get("dit_quantized", False), "Online LoRA only for quantized models; merging LoRA is unsupported."
        assert not config.get("lazy_load", False), "Lazy load mode does not support LoRA merging."
        model = wan_module(**model_kwargs)
        lora_adapter = LoraAdapter(model)
        lora_adapter.apply_lora(lora_configs, model_type=model_type)
    return model


def get_wan_model_class(distill_method):
    if distill_method is None:
        return WanModel
    return WanDistillModel


@RUNNER_REGISTER("wan2.1")
class WanRunner(DisaggMixin, DefaultRunner):
    supported_lora_modes = ("merge", "separate")

    _WARMUP_SHAPES = ((480, 480), (720, 1280))
    _WARMUP_PROMPTS = (
        "A boat crosses a lake.",
        "A small wooden boat crosses a calm lake in the early morning as the camera tracks it from the shore. Ripples spread behind the hull, mist drifts near the far bank, and the pale sky gradually brightens above the trees.",
    )
    _WARMUP_TASKS = ("t2v", "i2v", "flf2v")
    _SUPPORTS_GENERIC_WARMUP = True

    def __init__(self, config):
        self.distill_method = get_wan_distill_method(config)
        super().__init__(config)
        self.vae_cls = WanVAE
        self.tiny_vae_cls = WanVAE_tiny
        self.vae_name = config.get("vae_name", "Wan2.1_VAE.pth")
        self.tiny_vae_name = "taew2_1.pth"

    def close(self):
        if self.config.get("text_encoder_resident_blocks", 0):
            for encoder in getattr(self, "text_encoders", None) or ():
                if isinstance(encoder, T5EncoderModel):
                    encoder.release_resident_blocks()
        super().close()
        if self.config.get("cpu_weight_store"):
            self.model = self.text_encoders = self.vae_encoder = self.vae_decoder = None

    def check_num_frames_override(self, request_data) -> bool:
        """Reject explicit overrides and report whether the frame count is fixed."""
        fixed_frames = has_fixed_num_frames(self.config)
        if fixed_frames and request_data.get("num_frames") is not None:
            attention_type = self.config["self_attn_1_type"]
            raise ValueError(f"Wan num_frames cannot be overridden with self_attn_1_type={attention_type!r}; set num_frames in the startup config or choose another attention backend.")
        return fixed_frames

    def prepare_request(self, request_data):
        input_info = super().prepare_request(request_data)
        fixed_frames = self.check_num_frames_override(request_data)
        num_frames = getattr(input_info, "num_frames", None)
        if not fixed_frames and "num_frames" in self.get_supported_request_fields(input_info.task) and num_frames is not None:
            if num_frames < 1:
                raise ValueError(f"num_frames must be positive, got {num_frames}")
            temporal_stride = int(self.config["vae_stride"][0])
            if (num_frames - 1) % temporal_stride != 0:
                aligned_frames = align_num_frames(num_frames, temporal_stride)
                if is_main_process():
                    logger.warning(f"Wan num_frames must satisfy {temporal_stride}n+1; using {aligned_frames} instead of {num_frames}.")
                input_info.num_frames = aligned_frames

        if self.config.get("disagg_mode") in ("transformer", "decode"):
            return input_info

        task = input_info.task
        if task == "i2v":
            if not input_info.image_path:
                raise ValueError("Wan i2v requires image_path")
        elif task == "flf2v":
            if not input_info.image_path:
                raise ValueError("Wan flf2v requires image_path")
            if not input_info.last_frame_path:
                raise ValueError("Wan flf2v requires last_frame_path")
        elif task == "vace":
            if not (input_info.video_path or input_info.ref_image_paths):
                raise ValueError("Wan VACE requires video_path or ref_image_paths")
        return input_info

    def check_reuse_support(self):
        model_cls = self.config["model_cls"]
        if model_cls not in (
            "wan2.1",
            "wan2.2",
            "wan2.2_moe",
            "infinitetalk",
        ):
            raise NotImplementedError("Wan reuse currently supports Wan2.1, Wan2.2, and InfiniteTalk only")
        if model_cls != "infinitetalk" and any(task not in ("t2v", "i2v") for task in self.supported_tasks):
            raise NotImplementedError(f"Wan reuse does not support tasks: {self.supported_tasks}")

    @ProfilingContext4DebugL1("Warmup")
    def run_warmup(self):
        if not self.supports_generic_warmup():
            raise NotImplementedError(f"Wan warmup is not supported for {type(self).__name__}")
        if any(task not in self._WARMUP_TASKS for task in self.supported_tasks):
            raise NotImplementedError(f"Wan warmup does not support tasks: {self.supported_tasks}")

        if self.config.get("lazy_load", False):
            try:
                self.model = self.load_transformer()
                self.model.set_scheduler(self.scheduler)
                self._run_warmup()
            finally:
                self.clean_lazy_load_warmup()
        else:
            self._run_warmup()

        self._maybe_freeze_gc()

    def _run_warmup(self, task=None):
        task = self.config["task"] if task is None else task
        text_encoder_cache = {}
        scheduler = self.model.scheduler
        original_guide_scale = scheduler.sample_guide_scale

        try:
            for warmup_index, (height, width) in enumerate(self._WARMUP_SHAPES):
                latent_shape = self.get_warmup_latent_shape(height, width)
                logger.info(f"Warmup: {height}x{width}")
                try:
                    input_info, inputs = self._prepare_warmup_inputs(warmup_index, task, latent_shape, text_encoder_cache)
                    scheduler.generator = None
                    scheduler.prepare(seed=input_info.seed, latent_shape=latent_shape, image_encoder_output=inputs["image_encoder_output"])
                    if self.config.get("model_cls") == "wan2.2" and task == "i2v":
                        inputs["image_encoder_output"]["vae_encoder_out"] = None
                    try:
                        previous_step_index = None
                        for step_index in self.get_warmup_step_indices(scheduler):
                            if previous_step_index is not None and step_index != previous_step_index + 1:
                                scheduler.reset(seed=input_info.seed, latent_shape=latent_shape, step_index=step_index)
                            scheduler.step_pre(step_index=step_index)
                            self.model.infer(inputs)
                            scheduler.step_post()
                            previous_step_index = step_index
                    finally:
                        self.release_resident_blocks()
                        if self.config.get("cpu_offload", False) and self.config.get("offload_granularity") == "model":
                            for model in self.get_transformer_models():
                                model.to_cpu()
                    self.run_vae_decoder(scheduler.latents)
                    torch_device_module.synchronize()
                finally:
                    self.clear_warmup_state()
                    inputs = None
        finally:
            scheduler.sample_guide_scale = original_guide_scale

        logger.info("[Warmup] Warmup completed")

    def _prepare_warmup_inputs(self, warmup_index, task, latent_shape, text_encoder_cache):
        prompt = self._WARMUP_PROMPTS[warmup_index]
        input_info = self.get_input_info_type(task)(task=task, prompt=prompt)
        self.input_info = input_info
        self.model.scheduler.input_info = input_info
        if prompt not in text_encoder_cache:
            text_encoder_cache[prompt] = self.run_text_encoder(input_info)
        inputs = {
            "task": input_info.task,
            "text_encoder_output": text_encoder_cache[prompt],
            "image_encoder_output": self.get_warmup_image_encoder_output(latent_shape),
        }
        return input_info, inputs

    def supports_generic_warmup(self):
        # Specialized runners must opt in themselves; inherited support is not enough.
        return type(self).__dict__.get("_SUPPORTS_GENERIC_WARMUP", False)

    def get_warmup_latent_shape(self, target_height, target_width):
        _, stride_h, stride_w = self.config["vae_stride"]
        _, patch_h, patch_w = self.config.get("patch_size", (1, 2, 2))
        latent_h = max(1, target_height // stride_h // patch_h) * patch_h
        latent_w = max(1, target_width // stride_w // patch_w) * patch_w
        return self.get_latent_shape_with_lat_hw(latent_h, latent_w)

    def get_warmup_step_indices(self, scheduler):
        return (0,)

    def get_transformer_models(self):
        if isinstance(self.model, MultiModelStruct):
            return tuple(model for model in self.model.model if model is not None)
        return super().get_transformer_models()

    def get_warmup_image_encoder_output(self, latent_shape):
        task = self.config["task"]
        if task == "t2v":
            return None

        _, stride_h, stride_w = self.config["vae_stride"]
        first_frame = torch.zeros(
            1,
            3,
            latent_shape[-2] * stride_h,
            latent_shape[-1] * stride_w,
            device=self.init_device,
        )
        last_frame = torch.zeros_like(first_frame) if task == "flf2v" else None
        clip_encoder_out = self.run_image_encoder(first_frame, last_frame) if self.config.get("use_image_encoder", True) else None
        vae_encoder_out = self.get_warmup_vae_encoder_output(first_frame, latent_shape, last_frame)
        return {
            "clip_encoder_out": clip_encoder_out,
            "vae_encoder_out": vae_encoder_out,
        }

    def get_warmup_vae_encoder_output(self, first_frame, latent_shape, last_frame=None):
        latent_h, latent_w = latent_shape[-2:]
        if not self.config.get("changing_resolution", False):
            return self.get_vae_encoder_output(first_frame, latent_h, latent_w, last_frame)

        assert last_frame is None
        outputs = []
        for rate in self.config["resolution_rate"]:
            height = int(latent_h * rate) // 2 * 2
            width = int(latent_w * rate) // 2 * 2
            outputs.append(self.get_vae_encoder_output(first_frame, height, width))
        outputs.append(self.get_vae_encoder_output(first_frame, latent_h, latent_w))
        return outputs

    def clear_warmup_state(self):
        self.model.scheduler.clear()
        if hasattr(self.model, "cur_model_index"):
            self.model.cur_model_index = -1

    def clean_lazy_load_warmup(self):
        models = self.get_transformer_models() if getattr(self, "model", None) is not None else ()

        if models:
            torch_device_module.synchronize()
        for model in models:
            if hasattr(getattr(model, "transformer_infer", None), "offload_manager"):
                del model.transformer_infer.offload_manager
        self.scheduler.transformer_infer = None
        self.model = None
        for name in ("text_encoders", "image_encoder", "vae_encoder", "vae_decoder"):
            if hasattr(self, name):
                delattr(self, name)
        # Drop local model references before collecting device memory.
        model = None
        models = ()
        self.maybe_empty_cache(collect_garbage=True)

    def load_transformer(self):
        wan_model_kwargs = {"model_path": self.config["model_path"], "config": self.config, "device": self.init_device}
        lora_configs = self.config.get("lora_configs")
        if not lora_configs:
            model = get_wan_model_class(self.distill_method)(**wan_model_kwargs)
        else:
            model = build_wan_model_with_lora(WanModel, self.config, wan_model_kwargs, lora_configs, model_type="wan2.1")
        return model

    def _component_checkpoint(self, key, filename):
        """T5, CLIP and the full VAE initialize their own weights in dummy mode."""
        if self.config.get("dummy_model", False):
            return None
        return find_torch_model_path(self.config, key, filename)

    def load_image_encoder(self):
        image_encoder = None
        if has_image_context(self.config):
            # offload config
            clip_offload = self.config.get("clip_cpu_offload", self.config.get("cpu_offload", False))
            if clip_offload:
                clip_device = torch.device("cpu")
            else:
                clip_device = torch.device(AI_DEVICE)
            # quant_config
            clip_quantized = self.config.get("clip_quantized", False)
            if clip_quantized:
                clip_quant_scheme = self.config.get("clip_quant_scheme", None)
                assert clip_quant_scheme is not None
                tmp_clip_quant_scheme = clip_quant_scheme.split("-")[0]
                clip_model_name = f"models_clip_open-clip-xlm-roberta-large-vit-huge-14-{tmp_clip_quant_scheme}.pth"
                clip_quantized_ckpt = self._component_checkpoint("clip_quantized_ckpt", clip_model_name)
                clip_original_ckpt = None
            else:
                clip_quantized_ckpt = None
                clip_quant_scheme = None
                clip_model_name = "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"
                clip_original_ckpt = self._component_checkpoint("clip_original_ckpt", clip_model_name)

            image_encoder = CLIPModel(
                dtype=torch.float16,
                device=clip_device,
                checkpoint_path=clip_original_ckpt,
                clip_quantized=clip_quantized,
                clip_quantized_ckpt=clip_quantized_ckpt,
                quant_scheme=clip_quant_scheme,
                cpu_offload=clip_offload,
                use_31_block=self.config.get("use_31_block", True),
                load_from_rank0=False,
                dummy_model=self.config.get("dummy_model", False),
                attn_type=self.config.get("clip_attn_type", "torch_sdpa"),
                precast_patch_input=self.config.get("clip_precast_patch_input", True),
            )

        return image_encoder

    def _t5_rank0_only(self):
        return self.config.get("t5_rank0_only", False) and dist.is_initialized() and dist.get_world_size() > 1

    def load_text_encoder(self):
        if self._t5_rank0_only() and dist.get_rank() != 0:
            # Only global rank 0 holds T5; contexts are broadcast in run_text_encoder_batch.
            return [None]
        # offload config
        t5_offload = self.config.get("t5_cpu_offload", self.config.get("cpu_offload", False))
        if t5_offload:
            t5_device = torch.device("cpu")
        else:
            t5_device = torch.device(AI_DEVICE)
        tokenizer_path = self.config.get("t5_tokenizer_path") or os.path.join(self.config["model_path"], "google/umt5-xxl")
        # quant_config
        t5_quantized = self.config.get("t5_quantized", False)
        if t5_quantized:
            t5_quant_scheme = self.config.get("t5_quant_scheme", None)
            assert t5_quant_scheme is not None
            tmp_t5_quant_scheme = t5_quant_scheme.split("-")[0]
            t5_model_name = f"models_t5_umt5-xxl-enc-{tmp_t5_quant_scheme}.pth"
            t5_quantized_ckpt = self._component_checkpoint("t5_quantized_ckpt", t5_model_name)
            t5_original_ckpt = None
        else:
            t5_quant_scheme = None
            t5_quantized_ckpt = None
            t5_model_name = "models_t5_umt5-xxl-enc-bf16.pth"
            t5_original_ckpt = self._component_checkpoint("t5_original_ckpt", t5_model_name)

        text_encoder = T5EncoderModel(
            text_len=self.config["text_len"],
            dtype=torch.bfloat16,
            device=t5_device,
            checkpoint_path=t5_original_ckpt,
            tokenizer_path=tokenizer_path,
            shard_fn=None,
            cpu_offload=t5_offload,
            resident_blocks=self.config.get("text_encoder_resident_blocks", 0),
            release_resident_after_infer=self.config.get("text_encoder_release_block_offload_buffers", False),
            rms_norm_type=self.config.get("t5_rms_norm_type", "rmsnorm-triton"),
            t5_quantized=t5_quantized,
            t5_quantized_ckpt=t5_quantized_ckpt,
            quant_scheme=t5_quant_scheme,
            load_from_rank0=False,
            lazy_load=self.config.get("t5_lazy_load", False),
            dummy_model=self.config.get("dummy_model", False),
            cpu_weight_store=self.config.get("cpu_weight_store"),
        )

        text_encoders = [text_encoder]
        return text_encoders

    def get_vae_parallel(self):
        # VAE spatial collectives use WORLD independently of DiT TP/SP groups.
        # Every inference rank enters encoding, including TP replicas.
        if isinstance(self.config.get("parallel", False), bool):
            return self.config.get("parallel", False)
        if isinstance(self.config.get("parallel", False), dict):
            return self.config.get("parallel", {}).get("vae_parallel", True)
        return False

    @staticmethod
    def _resolve_vae_dtype(value, default=None):
        if value is None:
            return default
        if isinstance(value, str):
            try:
                return DTYPE_MAP[value]
            except KeyError as exc:
                raise ValueError(f"Unsupported VAE dtype: {value!r}") from exc
        return value

    def load_vae_encoder(self):
        # offload config
        vae_offload = self.config.get("vae_cpu_offload", self.config.get("cpu_offload", False))
        if vae_offload:
            vae_device = torch.device("cpu")
        else:
            vae_device = torch.device(AI_DEVICE)

        vae_config = {
            "vae_path": self._component_checkpoint("vae_path", self.vae_name),
            "device": vae_device,
            "parallel": self.get_vae_parallel(),
            "use_tiling": self.config.get("use_tiling_vae", False),
            "cpu_offload": vae_offload,
            "load_from_rank0": False,
            "use_lightvae": self.config.get("use_lightvae", False),
            "dummy_model": self.config.get("dummy_model", False),
            "dtype": self._resolve_vae_dtype(self.config.get("vae_dtype"), GET_DTYPE()),
        }
        if self.config.get("vae_weight_dtype") is not None:
            vae_config["weight_dtype"] = self._resolve_vae_dtype(self.config["vae_weight_dtype"])

        eden_video = self.config["task"] == "v2v" and "edenlive" in self.config.get("model_cls", "")
        if not eden_video and self.config["task"] not in ["i2v", "flf2v", "animate", "vace", "s2v", "rs2v"]:
            return None
        if self.config.get("cpu_weight_store"):
            vae_config["cpu_weight_store"] = self.config["cpu_weight_store"]
        return self.vae_cls(**vae_config)

    def load_vae_decoder(self):
        # offload config
        vae_offload = self.config.get("vae_cpu_offload", self.config.get("cpu_offload", False))
        if vae_offload:
            vae_device = torch.device("cpu")
        else:
            vae_device = torch.device(AI_DEVICE)

        vae_config = {
            "vae_path": self._component_checkpoint("vae_path", self.vae_name),
            "device": vae_device,
            "parallel": self.get_vae_parallel(),
            "use_tiling": self.config.get("use_tiling_vae", False),
            "cpu_offload": vae_offload,
            "use_lightvae": self.config.get("use_lightvae", False),
            "dtype": self._resolve_vae_dtype(self.config.get("vae_dtype"), GET_DTYPE()),
            "load_from_rank0": False,
            "dummy_model": self.config.get("dummy_model", False),
        }
        if self.config.get("vae_weight_dtype") is not None:
            vae_config["weight_dtype"] = self._resolve_vae_dtype(self.config["vae_weight_dtype"])
        if self.config.get("use_tae", False):
            vae_decoder = self.load_tiny_vae_decoder()
        else:
            if self.config.get("cpu_weight_store"):
                vae_config["cpu_weight_store"] = self.config["cpu_weight_store"]
            vae_decoder = self.vae_cls(**vae_config)
        return self._configure_vae_compile(vae_decoder, components=("decoder",))

    def _configure_vae_compile(self, codec, *, components=("encoder", "decoder")):
        """Compile selected codec components only when vae_use_compile is enabled."""
        if codec is None or not self.config.get("vae_use_compile", False):
            return codec
        compiled = set(getattr(codec, "_lightx2v_compiled_components", ()))
        requested = set(components) - compiled
        if not requested:
            return codec
        methods = {name: getattr(codec, f"compile_{name}", None) for name in requested}
        if not all(callable(method) for method in methods.values()):
            raise NotImplementedError(f"{type(codec).__name__} does not support vae_use_compile=true for {sorted(requested)}")
        for name in sorted(requested):
            methods[name]()
        compiled.update(requested)
        codec._lightx2v_compiled_components = compiled
        codec._lightx2v_vae_encoder_compiled = "encoder" in compiled
        codec._lightx2v_vae_decoder_compiled = "decoder" in compiled
        return codec

    def load_tiny_vae_decoder(self, *, codec_cls=None):
        """Load Wan-family TAE weights and optional compatible output decoder."""
        tae_path = find_torch_model_path(self.config, "tae_path", self.tiny_vae_name)
        decoder = (codec_cls or self.tiny_vae_cls)(
            vae_path=tae_path,
            dtype=self._resolve_vae_dtype(self.config.get("tae_dtype"), torch.bfloat16),
            device=self.init_device,
            need_scaled=self.config.get("need_scaled", False),
        ).to(AI_DEVICE)
        decoder_path = self.config.get("tae_decoder_path")
        if decoder_path:
            if str(decoder_path).endswith(".safetensors"):
                from safetensors.torch import load_file

                state = load_file(decoder_path, device="cpu")
            else:
                state = torch.load(decoder_path, map_location="cpu", weights_only=True)
            state = {key.removeprefix("decoder."): value for key, value in state.items() if key.startswith("decoder.")}
            decoder.taehv.decoder.load_state_dict(state, strict=True)
        return self._configure_vae_compile(decoder, components=("decoder",))

    def load_vae(self):
        vae_encoder = self.load_vae_encoder()
        if vae_encoder is None or self.config.get("use_tae", False):
            vae_decoder = self.load_vae_decoder()
        else:
            vae_decoder = vae_encoder
        self._configure_vae_compile(vae_encoder, components=("encoder",))
        self._configure_vae_compile(vae_decoder, components=("decoder",))
        return vae_encoder, vae_decoder

    def init_scheduler(self):
        super().init_scheduler()
        if self.config.get("disagg_mode") == "decode":
            return
        self.scheduler = create_wan_scheduler(self.config)

    def init_modules(self):
        if self.config.get("disagg_mode"):
            self.init_disagg(self.config)
        super().init_modules()

    @ProfilingContext4DebugL2("Load models")
    def load_model(self):
        disagg_mode = self.config.get("disagg_mode")
        if disagg_mode == "encoder":
            logger.info("[Disagg] Loading models for ENCODER role (Wan)...")
            self.model = None
            self.text_encoders = self.load_text_encoder()
            self.image_encoder = self.load_image_encoder()
            self.vae_encoder, self.vae_decoder = self.load_vae()
            self.vsr_model = None
        elif disagg_mode == "transformer":
            logger.info("[Disagg] Loading models for TRANSFORMER role (Wan)...")
            self.model = self.load_transformer()
            self.text_encoders = None
            self.image_encoder = None
            # Skip VAE if a dedicated Decoder service handles Phase 2
            if self.config.get("disagg_config", {}).get("decoder_engine_rank") is not None:
                self.vae_encoder, self.vae_decoder = None, None
            else:
                self.vae_encoder, self.vae_decoder = self.load_vae()
            self.vsr_model = None
        elif disagg_mode == "decode":
            logger.info("[Disagg] Loading models for DECODE role (Wan)...")
            self.model = None
            self.text_encoders = None
            self.image_encoder = None
            self.vae_encoder = None
            self.vae_decoder = self.load_vae_decoder()
            self.vsr_model = None
        else:
            super().load_model()

    def _run_transformer_role(self):
        """Run DiT; send latents to Phase 2 Decoder if configured, else VAE-decode locally."""
        self.init_run()
        for segment_idx in range(self.video_segment_num):
            logger.info(f"🔄 start segment {segment_idx + 1}/{self.video_segment_num}")
            self.check_stop()
            self.init_run_segment(segment_idx)
            latents = self.run_segment(segment_idx)
            if self._disagg_p2_sender is not None:
                self.send_transformer_outputs(latents)
                self.end_run()
                return None
            else:
                if self.config.get("use_stream_vae", False):
                    frames = []
                    for frame_segment in self.run_vae_decoder_stream(latents):
                        frames.append(frame_segment)
                    self.gen_video = torch.cat(frames, dim=2)
                else:
                    self.gen_video = self.run_vae_decoder(latents)
                self.end_run_segment(segment_idx)
        gen_video_final = self.process_images_after_vae_decoder()
        self.end_run()
        return gen_video_final

    def run_segment(self, segment_idx=0):
        try:
            return super().run_segment(segment_idx)
        finally:
            # Drop resident weights before VAE decode, including on cancellation.
            self.release_resident_blocks()

    def release_resident_blocks(self):
        if self.config["model_cls"] == "wan2.1":
            infer = self.model.transformer_infer
            if isinstance(infer, WanOffloadTransformerInfer):
                infer.release_resident_blocks()

    def reuse_key(self):
        reuse_key = {
            "task": self.input_info.task,
            "prompt": self.input_info.prompt,
            "negative_prompt": self.input_info.negative_prompt,
            "num_frames": self.get_num_frames(),
        }
        if "size" in self.get_supported_request_fields(self.input_info.task):
            reuse_key["size"] = list(self.get_target_size())
        if self.input_info.task == "i2v":
            reuse_key["image_path"] = self.input_info.image_path
        return reuse_key

    def reuse_input_info(self):
        return {
            "latent_shape": [int(dim) for dim in self.input_info.latent_shape],
            "size": [int(dim) for dim in self.input_info.size],
        }

    def _run_pipeline_local(self):
        self.prepare_reuse_output()
        try:
            self.inputs = self.prepare_pipeline_inputs()
            self.stage_reuse_cache()
            result = self.run_main()
            self.commit_reuse_result()
            return result
        except Exception:
            self.discard_reuse_result()
            raise
        finally:
            if self.input_info is not None:
                self.end_run()

    def _run_pipeline_disagg_encoder(self, request_config):
        self.inputs = self.run_input_encoder()
        request_config = self.build_disagg_request_config(self.input_info, request_config)
        latent_shape = list(self.input_info.latent_shape)
        self.send_encoder_outputs(self.inputs, latent_shape, request_config)
        logger.info("[Disagg] Encoder role completed.")
        return None

    def _run_pipeline_disagg_transformer(self, request_config):
        self.inputs = self.receive_encoder_outputs(request_config)
        self.inputs["task"] = self.input_info.task
        latent_shape = self.inputs.get("latent_shape")
        if latent_shape:
            self.input_info.latent_shape = latent_shape
        return self._run_transformer_role()

    def _run_pipeline_disagg_decode(self, request_config):
        # Decoder role: receive DiT latents, run VAE, save video
        latents = self.receive_transformer_outputs(request_config)
        self.gen_video = self.run_vae_decoder(latents)
        self.gen_video_final = self.gen_video
        return self.process_images_after_vae_decoder()

    @ProfilingContext4DebugL1("RUN pipeline", recorder_mode=GET_RECORDER_MODE(), metrics_func=monitor_cli.lightx2v_worker_request_duration, metrics_labels=["WanRunner"])
    def run_pipeline(self, input_info):
        if GET_RECORDER_MODE():
            monitor_cli.lightx2v_worker_request_count.inc()
        disagg_mode = self.config.get("disagg_mode")
        if disagg_mode in ("transformer", "decode"):
            input_info.update(self._disagg_request_config or {})
        self.input_info = input_info
        request_config = self.build_disagg_request_config(input_info) if disagg_mode else None

        try:
            if disagg_mode == "encoder":
                gen_video_final = self._run_pipeline_disagg_encoder(request_config)
            elif disagg_mode == "transformer":
                gen_video_final = self._run_pipeline_disagg_transformer(request_config)
            elif disagg_mode == "decode":
                gen_video_final = self._run_pipeline_disagg_decode(request_config)
            else:
                gen_video_final = self._run_pipeline_local()
        finally:
            if disagg_mode:
                self._disagg_request_config = None

        if GET_RECORDER_MODE():
            monitor_cli.lightx2v_worker_request_success.inc()
        return gen_video_final

    @ProfilingContext4DebugL1(
        "Run Text Encoder",
        recorder_mode=GET_RECORDER_MODE(),
        metrics_func=monitor_cli.lightx2v_run_text_encode_duration,
        metrics_labels=["WanRunner"],
    )
    def run_text_encoder(self, input_info):
        return self.run_text_encoder_batch([input_info.prompt], [input_info.negative_prompt])

    def _encode_text_contexts(self, prompts):
        embeddings = self.text_encoders[0].infer(prompts)
        return torch.stack([torch.cat([value, value.new_zeros(self.config["text_len"] - value.size(0), value.size(1))]) for value in embeddings])

    def _encode_text_contexts_on_rank0(self, prompts, negative_prompts):
        enable_cfg = self.config.get("enable_cfg", False)
        names = ["context", "context_null"] if enable_cfg else ["context"]
        if dist.get_rank() == 0:
            tensors = [self._encode_text_contexts(prompts)]
            if enable_cfg:
                tensors.append(self._encode_text_contexts(negative_prompts))
            meta = [[(t.shape, t.dtype) for t in tensors]]
        else:
            tensors, meta = None, [None]
        dist.broadcast_object_list(meta, src=0)
        if tensors is None:
            tensors = [torch.empty(shape, dtype=dtype, device=AI_DEVICE) for shape, dtype in meta[0]]
        for tensor in tensors:
            dist.broadcast(tensor, src=0)
        output = dict(zip(names, tensors))
        if not enable_cfg:
            output["context_null"] = None
        elif self.config.get("cfg_parallel", False):
            # Keep the same per-rank keys as the regular CFG-parallel path.
            cfg_p_rank = dist.get_rank(self.config["device_mesh"].get_group(mesh_dim="cfg_p"))
            output.pop("context_null" if cfg_p_rank == 0 else "context")
        return output

    def run_text_encoder_batch(self, prompts, negative_prompts=None):
        """Encode a caller-selected prompt batch with the usual Wan padding."""
        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            self.text_encoders = self.load_text_encoder()

        if GET_RECORDER_MODE():
            for prompt in prompts:
                monitor_cli.lightx2v_input_prompt_len.observe(len(prompt))

        if self._t5_rank0_only():
            text_encoder_output = self._encode_text_contexts_on_rank0(prompts, negative_prompts)
        elif self.config.get("enable_cfg", False) and self.config.get("cfg_parallel", False):
            cfg_p_group = self.config["device_mesh"].get_group(mesh_dim="cfg_p")
            cfg_p_rank = dist.get_rank(cfg_p_group)
            if cfg_p_rank == 0:
                text_encoder_output = {"context": self._encode_text_contexts(prompts)}
            else:
                text_encoder_output = {"context_null": self._encode_text_contexts(negative_prompts)}
        else:
            text_encoder_output = {
                "context": self._encode_text_contexts(prompts),
                "context_null": self._encode_text_contexts(negative_prompts) if self.config.get("enable_cfg", False) else None,
            }

        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            del self.text_encoders[0]
            self.maybe_empty_cache()

        return text_encoder_output

    @ProfilingContext4DebugL1(
        "Run Image Encoder",
        recorder_mode=GET_RECORDER_MODE(),
        metrics_func=monitor_cli.lightx2v_run_img_encode_duration,
        metrics_labels=["WanRunner"],
    )
    def run_image_encoder(self, first_frame, last_frame=None):
        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            self.image_encoder = self.load_image_encoder()
        if last_frame is None:
            clip_encoder_out = self.image_encoder.visual([first_frame]).squeeze(0).to(GET_DTYPE())
        else:
            clip_encoder_out = self.image_encoder.visual([first_frame, last_frame]).squeeze(0).to(GET_DTYPE())
        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            del self.image_encoder
            self.maybe_empty_cache()
        return clip_encoder_out

    def _adjust_latent_for_grid_splitting(self, latent_h, latent_w, world_size):
        """
        Adjust latent dimensions for optimal 2D grid splitting.
        Prefers balanced grids like 2x4 or 4x2 over 1x8 or 8x1.
        """
        world_size_h, world_size_w = 1, 1
        if world_size <= 1:
            return latent_h, latent_w, world_size_h, world_size_w

        # Define priority grids for different world sizes
        priority_grids = []
        if world_size == 8:
            # For 8 cards, prefer 2x4 and 4x2 over 1x8 and 8x1
            priority_grids = [(2, 4), (4, 2), (1, 8), (8, 1)]
        elif world_size == 4:
            priority_grids = [(2, 2), (1, 4), (4, 1)]
        elif world_size == 2:
            priority_grids = [(1, 2), (2, 1)]
        else:
            # For other sizes, try factor pairs
            for h in range(1, int(np.sqrt(world_size)) + 1):
                if world_size % h == 0:
                    w = world_size // h
                    priority_grids.append((h, w))

        # Try priority grids first
        for world_size_h, world_size_w in priority_grids:
            if latent_h % world_size_h == 0 and latent_w % world_size_w == 0:
                return latent_h, latent_w, world_size_h, world_size_w

        # If no perfect fit, find minimal padding solution
        best_grid = (1, world_size)  # fallback
        min_total_padding = float("inf")

        for world_size_h, world_size_w in priority_grids:
            # Calculate required padding
            pad_h = (world_size_h - (latent_h % world_size_h)) % world_size_h
            pad_w = (world_size_w - (latent_w % world_size_w)) % world_size_w
            total_padding = pad_h + pad_w

            # Prefer grids with minimal total padding
            if total_padding < min_total_padding:
                min_total_padding = total_padding
                best_grid = (world_size_h, world_size_w)

        # Apply padding
        world_size_h, world_size_w = best_grid
        pad_h = (world_size_h - (latent_h % world_size_h)) % world_size_h
        pad_w = (world_size_w - (latent_w % world_size_w)) % world_size_w

        return latent_h + pad_h, latent_w + pad_w, world_size_h, world_size_w

    @staticmethod
    def _get_vae_encode_2d_plan(video_height, video_width, world_size_h, world_size_w, cur_rank):
        spatial_ratio = 8
        latent_h = video_height // spatial_ratio
        latent_w = video_width // spatial_ratio

        if world_size_h * world_size_w <= cur_rank:
            raise ValueError(f"Rank {cur_rank} is outside the {world_size_h}x{world_size_w} VAE parallel grid")
        if latent_h % world_size_h != 0 or latent_w % world_size_w != 0:
            raise ValueError(f"VAE input latent shape {latent_h}x{latent_w} is not divisible by the {world_size_h}x{world_size_w} parallel grid")

        chunk_h = latent_h // world_size_h
        chunk_w = latent_w // world_size_w
        padding_size = 1
        video_chunk_h = chunk_h * spatial_ratio
        video_chunk_w = chunk_w * spatial_ratio
        video_padding = padding_size * spatial_ratio
        cur_rank_h = cur_rank // world_size_w
        cur_rank_w = cur_rank % world_size_w

        if world_size_h == 1:
            h_start, h_end = 0, video_height
        elif cur_rank_h == 0:
            h_start, h_end = 0, video_chunk_h + 2 * video_padding
        elif cur_rank_h == world_size_h - 1:
            h_start, h_end = video_height - (video_chunk_h + 2 * video_padding), video_height
        else:
            h_start = cur_rank_h * video_chunk_h - video_padding
            h_end = (cur_rank_h + 1) * video_chunk_h + video_padding

        if world_size_w == 1:
            w_start, w_end = 0, video_width
        elif cur_rank_w == 0:
            w_start, w_end = 0, video_chunk_w + 2 * video_padding
        elif cur_rank_w == world_size_w - 1:
            w_start, w_end = video_width - (video_chunk_w + 2 * video_padding), video_width
        else:
            w_start = cur_rank_w * video_chunk_w - video_padding
            w_end = (cur_rank_w + 1) * video_chunk_w + video_padding

        return {
            "h_start": h_start,
            "h_end": h_end,
            "w_start": w_start,
            "w_end": w_end,
            "chunk_h": chunk_h,
            "chunk_w": chunk_w,
            "padding_size": padding_size,
            "world_size_h": world_size_h,
            "world_size_w": world_size_w,
            "cur_rank_h": cur_rank_h,
            "cur_rank_w": cur_rank_w,
        }

    def _resolve_vae_encode_grid(self, latent_h, latent_w):
        if not getattr(self.vae_encoder, "parallel", False) or not getattr(self.vae_encoder, "use_2d_split", False) or not dist.is_initialized() or dist.get_world_size() <= 1:
            return None, None

        world_size = dist.get_world_size()
        world_size_h, world_size_w = self.vae_encoder.calculate_2d_grid(latent_h, latent_w, world_size)
        if world_size_h * world_size_w != world_size or latent_h % world_size_h != 0 or latent_w % world_size_w != 0:
            raise ValueError(f"VAE grid {world_size_h}x{world_size_w} cannot split latent shape {latent_h}x{latent_w} across {world_size} ranks")
        return world_size_h, world_size_w

    def _build_vae_encoder_input(self, first_frame, last_frame, height, width, world_size_h, world_size_w):
        first_frame = torch.nn.functional.interpolate(first_frame.cpu(), size=(height, width), mode="bicubic")
        if last_frame is not None:
            last_frame = torch.nn.functional.interpolate(last_frame.cpu(), size=(height, width), mode="bicubic")

        plan = None
        if (
            getattr(self.vae_encoder, "parallel", False)
            and getattr(self.vae_encoder, "use_2d_split", False)
            and dist.is_initialized()
            and dist.get_world_size() > 1
            and world_size_h is not None
            and world_size_w is not None
        ):
            if world_size_h * world_size_w != dist.get_world_size():
                raise ValueError(f"VAE parallel grid {world_size_h}x{world_size_w} does not match world size {dist.get_world_size()}")
            plan = self._get_vae_encode_2d_plan(height, width, world_size_h, world_size_w, dist.get_rank())
            h_start, h_end = plan["h_start"], plan["h_end"]
            w_start, w_end = plan["w_start"], plan["w_end"]
        else:
            h_start, h_end = 0, height
            w_start, w_end = 0, width

        num_frames = self.get_num_frames()
        if num_frames < 1:
            raise ValueError(f"num_frames must be positive, got {num_frames}")
        if last_frame is not None and num_frames < 2:
            raise ValueError("num_frames must be at least 2 when last_frame is provided")

        vae_dtype = self.vae_encoder.dtype
        vae_input = torch.zeros(
            first_frame.shape[0],
            first_frame.shape[1],
            num_frames,
            h_end - h_start,
            w_end - w_start,
            device=AI_DEVICE,
            dtype=vae_dtype,
        )
        vae_input[:, :, 0] = first_frame[:, :, h_start:h_end, w_start:w_end].to(device=AI_DEVICE, dtype=vae_dtype)
        if last_frame is not None:
            vae_input[:, :, -1] = last_frame[:, :, h_start:h_end, w_start:w_end].to(device=AI_DEVICE, dtype=vae_dtype)

        return vae_input, plan

    @ProfilingContext4DebugL1(
        "Run VAE Encoder",
        recorder_mode=GET_RECORDER_MODE(),
        metrics_func=monitor_cli.lightx2v_run_vae_encoder_image_duration,
        metrics_labels=["WanRunner"],
    )
    def run_vae_encoder(self, first_frame, last_frame=None):
        h, w = first_frame.shape[2:]
        target_height, target_width = self.get_target_size()

        # Calculate initial latent dimensions
        ori_latent_h, ori_latent_w = image_latent_size((h, w), (target_height, target_width), self.config["vae_stride"], self.config["patch_size"])

        # Only the parallel VAE needs spatial dimensions divisible by its grid.
        if self.get_vae_parallel() and dist.is_initialized() and dist.get_world_size() > 1:
            latent_h, latent_w, world_size_h, world_size_w = self._adjust_latent_for_grid_splitting(ori_latent_h, ori_latent_w, dist.get_world_size())
            logger.info(f"ori latent: {ori_latent_h}x{ori_latent_w}, adjust_latent: {latent_h}x{latent_w}, grid: {world_size_h}x{world_size_w}")
        else:
            latent_h, latent_w = ori_latent_h, ori_latent_w

        latent_shape = self.get_latent_shape_with_lat_hw(latent_h, latent_w)  # Important: latent_shape is used to set the input_info

        if self.config.get("changing_resolution", False):
            assert last_frame is None
            vae_encode_out_list = []
            for i in range(len(self.config["resolution_rate"])):
                latent_h_tmp, latent_w_tmp = (
                    int(latent_h * self.config["resolution_rate"][i]) // 2 * 2,
                    int(latent_w * self.config["resolution_rate"][i]) // 2 * 2,
                )
                vae_encode_out_list.append(self.get_vae_encoder_output(first_frame, latent_h_tmp, latent_w_tmp))
            vae_encode_out_list.append(self.get_vae_encoder_output(first_frame, latent_h, latent_w))
            return vae_encode_out_list, latent_shape
        else:
            if last_frame is not None:
                first_frame_size = first_frame.shape[2:]
                last_frame_size = last_frame.shape[2:]
                if first_frame_size != last_frame_size:
                    last_frame_resize_ratio = max(first_frame_size[0] / last_frame_size[0], first_frame_size[1] / last_frame_size[1])
                    last_frame_size = [
                        round(last_frame_size[0] * last_frame_resize_ratio),
                        round(last_frame_size[1] * last_frame_resize_ratio),
                    ]
                    last_frame = TF.center_crop(last_frame, last_frame_size)
            vae_encoder_out = self.get_vae_encoder_output(first_frame, latent_h, latent_w, last_frame)
            return vae_encoder_out, latent_shape

    def get_vae_encoder_output(self, first_frame, lat_h, lat_w, last_frame=None):
        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            self.vae_encoder = self._configure_vae_compile(self.load_vae_encoder(), components=("encoder",))

        h = lat_h * self.config["vae_stride"][1]
        w = lat_w * self.config["vae_stride"][2]
        world_size_h, world_size_w = self._resolve_vae_encode_grid(lat_h, lat_w)
        msk = torch.ones(
            1,
            self.get_num_frames(),
            lat_h,
            lat_w,
            device=torch.device(AI_DEVICE),
        )
        if last_frame is not None:
            msk[:, 1:-1] = 0
        else:
            msk[:, 1:] = 0

        msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
        msk = msk.view(1, msk.shape[1] // 4, 4, lat_h, lat_w)
        msk = msk.transpose(1, 2)[0]

        vae_input, encode_plan = self._build_vae_encoder_input(first_frame, last_frame, h, w, world_size_h, world_size_w)
        if encode_plan is None:
            vae_encoder_out = self.vae_encoder.encode(vae_input, world_size_h=world_size_h, world_size_w=world_size_w)
        else:
            vae_encoder_out = self.vae_encoder.encode_local_2d(
                vae_input,
                chunk_h=encode_plan["chunk_h"],
                chunk_w=encode_plan["chunk_w"],
                padding_size=encode_plan["padding_size"],
                world_size_h=encode_plan["world_size_h"],
                world_size_w=encode_plan["world_size_w"],
                cur_rank_h=encode_plan["cur_rank_h"],
                cur_rank_w=encode_plan["cur_rank_w"],
            )

        if self.config.get("lazy_load", False) or self.config.get("unload_modules", False):
            del self.vae_encoder
            self.maybe_empty_cache()
        vae_encoder_out = torch.concat([msk, vae_encoder_out]).to(GET_DTYPE())
        return vae_encoder_out

    def get_encoder_output_i2v(self, clip_encoder_out, vae_encoder_out, text_encoder_output, img=None):
        image_encoder_output = {
            "clip_encoder_out": clip_encoder_out,
            "vae_encoder_out": vae_encoder_out,
        }
        return {
            "text_encoder_output": text_encoder_output,
            "image_encoder_output": image_encoder_output,
        }

    def get_latent_shape_with_lat_hw(self, latent_h, latent_w):
        latent_shape = [
            self.config.get("num_channels_latents", 16),
            (self.get_num_frames() - 1) // self.config["vae_stride"][0] + 1,
            latent_h,
            latent_w,
        ]
        return latent_shape

    def get_latent_shape_with_target_hw(self):
        target_height, target_width = self.get_target_size()

        latent_shape = [
            self.config.get("num_channels_latents", 16),
            (self.get_num_frames() - 1) // self.config["vae_stride"][0] + 1,
            int(target_height) // self.config["vae_stride"][1],
            int(target_width) // self.config["vae_stride"][2],
        ]
        return latent_shape


class MultiModelStruct:
    def __init__(self, model_list, config, num_train_timesteps=1000):
        self.model = model_list  # [high_noise_model, low_noise_model]
        assert len(self.model) == 2, "MultiModelStruct only supports 2 models now."
        self.config = config
        self.cur_model_index = -1
        self.distill_method = get_wan_distill_method(config)
        if self.distill_method not in (None, "dmd2"):
            raise NotImplementedError(f"MultiModelStruct does not support distill_method {self.distill_method!r}")

        if self.distill_method == "dmd2":
            self.boundary_step_index = self.config["boundary_step_index"]
            logger.info(f"boundary_step_index: {self.boundary_step_index}")
        elif self.distill_method is None:
            self.boundary = self.config["boundary"]
            self.boundary_timestep = self.boundary * num_train_timesteps
            logger.info(f"boundary: {self.boundary}, boundary_timestep: {self.boundary_timestep}")

    def close_numa_cpu_weights(self):
        error = None
        for model in self.model:
            if model is None:
                continue
            try:
                model.close_numa_cpu_weights()
            except BaseException as cleanup_error:
                if error is None:
                    error = cleanup_error
                else:
                    error.add_note(f"Another NUMA model cleanup also failed: {cleanup_error!r}")
        if error is not None:
            raise error

    def uses_high_noise_model(self):
        if self.distill_method == "dmd2":
            return self.scheduler.step_index < self.boundary_step_index
        elif self.distill_method is None:
            return self.scheduler.timesteps[self.scheduler.step_index] >= self.boundary_timestep

    def get_switch_step_index(self):
        if self.distill_method == "dmd2":
            return self.boundary_step_index
        elif self.distill_method is None:
            return len(torch.nonzero(self.scheduler.timesteps >= self.boundary_timestep, as_tuple=True)[0])

    @property
    def device(self):
        return self.model[self.cur_model_index].device

    def set_scheduler(self, shared_scheduler):
        self.scheduler = shared_scheduler
        for model in self.model:
            if model is not None:
                model.set_scheduler(shared_scheduler)

    def infer(self, inputs):
        self.get_current_model_index()
        if not self.config.get("lazy_load", False) and not self.config.get("unload_modules", False):
            self.model[self.cur_model_index].infer(inputs)
        else:
            if self.model[self.cur_model_index] is not None:
                self.model[self.cur_model_index].infer(inputs)
            else:
                if self.cur_model_index == 0:
                    lora_configs = self.config.get("lora_configs")
                    high_model_kwargs = {
                        "model_path": self.high_noise_model_path,
                        "config": self.config,
                        "device": self.init_device,
                        "model_type": "wan2.2_moe_high_noise",
                    }
                    if not lora_configs:
                        high_noise_model = get_wan_model_class(self.distill_method)(**high_model_kwargs)
                    else:
                        assert self.config.get("lora_mode", "merge") == "separate"
                        high_noise_model = build_wan_model_with_lora(WanModel, self.config, high_model_kwargs, lora_configs, model_type="high_noise_model")
                    high_noise_model.set_scheduler(self.scheduler)
                    self.model[0] = high_noise_model
                    self.model[0].infer(inputs)
                elif self.cur_model_index == 1:
                    lora_configs = self.config.get("lora_configs")
                    low_model_kwargs = {
                        "model_path": self.low_noise_model_path,
                        "config": self.config,
                        "device": self.init_device,
                        "model_type": "wan2.2_moe_low_noise",
                    }
                    if not lora_configs:
                        low_noise_model = get_wan_model_class(self.distill_method)(**low_model_kwargs)
                    else:
                        assert self.config.get("lora_mode", "merge") == "separate"
                        low_noise_model = build_wan_model_with_lora(WanModel, self.config, low_model_kwargs, lora_configs, model_type="low_noise_model")
                    low_noise_model.set_scheduler(self.scheduler)
                    self.model[1] = low_noise_model
                    self.model[1].infer(inputs)

    @ProfilingContext4DebugL2("Switch models in infer_main costs")
    def get_current_model_index(self):
        if self.uses_high_noise_model():
            logger.info(f"using - HIGH - noise model at step_index {self.scheduler.step_index + 1}")
            if self.config.get("enable_cfg", False):
                self.scheduler.sample_guide_scale = self.config["sample_guide_scale"][0]
            if self.config.get("cpu_offload", False) and self.config.get("offload_granularity", "block") == "model":
                if self.cur_model_index == -1:
                    self.to_cuda(model_index=0)
                elif self.cur_model_index == 1:  # 1 -> 0
                    self.offload_cpu(model_index=1)
                    self.to_cuda(model_index=0)
            self.cur_model_index = 0
        else:
            logger.info(f"using - LOW - noise model at step_index {self.scheduler.step_index + 1}")
            if self.config.get("enable_cfg", False):
                self.scheduler.sample_guide_scale = self.config["sample_guide_scale"][1]
            if self.config.get("cpu_offload", False) and self.config.get("offload_granularity", "block") == "model":
                if self.cur_model_index == -1:
                    self.to_cuda(model_index=1)
                elif self.cur_model_index == 0:  # 0 -> 1
                    self.offload_cpu(model_index=0)
                    self.to_cuda(model_index=1)
            self.cur_model_index = 1

    def offload_cpu(self, model_index):
        self.model[model_index].to_cpu()

    def to_cuda(self, model_index):
        self.model[model_index].to_cuda()


@RUNNER_REGISTER("wan2.2_moe")
class Wan22MoeRunner(WanRunner):
    _SUPPORTS_GENERIC_WARMUP = True

    def get_supported_tasks(self):
        if (
            self.config["task"] == "i2v"
            and self.config.get("distill_method") == "dmd2"
            and not self.config.get("use_image_encoder", True)
            and not self.config.get("enable_reuse")
            and not self.config.get("disagg_mode")
        ):
            return ("i2v", "flf2v")
        return super().get_supported_tasks()

    def prepare_request(self, request_data):
        if request_data.get("task") is None:
            request_data = dict(request_data, task=self.config["task"])
        return super().prepare_request(request_data)

    def run_input_encoder(self):
        if self.input_info.task == "flf2v":
            return self._run_input_encoder_local_flf2v()
        return self._run_input_encoder_local_i2v()

    def __init__(self, config):
        super().__init__(config)
        if config.get("disagg_mode") not in ("encoder", "decode"):
            self.high_noise_model_path, self.low_noise_model_path = resolve_moe_paths(config)

    def get_warmup_step_indices(self, scheduler):
        step_count = len(scheduler.timesteps)
        switch_step_index = self.model.get_switch_step_index()
        return (0, switch_step_index) if 0 < switch_step_index < step_count else (0,)

    def load_transformer(self):
        # encoder -> high_noise_model -> low_noise_model -> vae -> video_output
        if not self.config.get("lazy_load", False) and not self.config.get("unload_modules", False):
            lora_configs = self.config.get("lora_configs")
            high_model_kwargs = {
                "model_path": self.high_noise_model_path,
                "config": self.config,
                "device": self.init_device,
                "model_type": "wan2.2_moe_high_noise",
            }
            low_model_kwargs = {
                "model_path": self.low_noise_model_path,
                "config": self.config,
                "device": self.init_device,
                "model_type": "wan2.2_moe_low_noise",
            }
            model_struct = MultiModelStruct([None, None], self.config)
            try:
                if not lora_configs:
                    model_class = get_wan_model_class(self.distill_method)
                    model_struct.model[0] = model_class(**high_model_kwargs)
                    model_struct.model[1] = model_class(**low_model_kwargs)
                else:
                    model_struct.model[0] = build_wan_model_with_lora(WanModel, self.config, high_model_kwargs, lora_configs, model_type="high_noise_model")
                    model_struct.model[1] = build_wan_model_with_lora(WanModel, self.config, low_model_kwargs, lora_configs, model_type="low_noise_model")
            except BaseException as error:
                if self.config.get("cpu_offload_numa", False):
                    try:
                        model_struct.close_numa_cpu_weights()
                    except BaseException as cleanup_error:
                        error.add_note(f"NUMA model construction cleanup also failed: {cleanup_error!r}")
                raise
            return model_struct
        else:
            model_struct = MultiModelStruct([None, None], self.config)
            model_struct.low_noise_model_path = self.low_noise_model_path
            model_struct.high_noise_model_path = self.high_noise_model_path
            model_struct.init_device = self.init_device
            return model_struct

    def switch_lora(self, high_lora_path: str = None, high_lora_strength: float = 1.0, low_lora_path: str = None, low_lora_strength: float = 1.0):
        """
        Switch LoRA weights dynamically for Wan2.2 MoE models.
        This method handles both high_noise_model and low_noise_model separately.

        Args:
            high_lora_path: Path to the high_noise_model LoRA safetensors file
            high_lora_strength: High noise model LoRA strength (default: 1.0)
            low_lora_path: Path to the low_noise_model LoRA safetensors file
            low_lora_strength: Low noise model LoRA strength (default: 1.0)

        Returns:
            bool: True if LoRA was successfully switched, False otherwise
        """
        if self.config.get("lora_mode", "merge") != "separate":
            raise ValueError("switch_lora requires lora_mode='separate'")
        if not hasattr(self, "model") or self.model is None:
            logger.error("Model not loaded. Please load model first.")
            return False

        # Lazy loading can leave one or both experts unloaded. Check both before updating either.
        high, low = self.model.model
        if (high_lora_path is not None and high is None) or (low_lora_path is not None and low is None):
            logger.error("Cannot switch LoRA on an unloaded Wan2.2 expert. Set lora_configs at startup.")
            return False

        if high_lora_path is not None:
            logger.info(f"Switching high_noise_model LoRA to: {high_lora_path} with strength={high_lora_strength}")
            high._update_lora(high_lora_path, high_lora_strength)

        if low_lora_path is not None:
            logger.info(f"Switching low_noise_model LoRA to: {low_lora_path} with strength={low_lora_strength}")
            low._update_lora(low_lora_path, low_lora_strength)

        logger.info("LoRA switched successfully for Wan2.2 MoE models")
        return True


@RUNNER_REGISTER("wan2.2")
class Wan22DenseRunner(WanRunner):
    _SUPPORTS_GENERIC_WARMUP = True

    def __init__(self, config):
        super().__init__(config)
        self.vae_encoder_need_img_original = True
        self.vae_cls = Wan2_2_VAE
        self.tiny_vae_cls = Wan2_2_VAE_tiny
        self.vae_name = "Wan2.2_VAE.pth"
        self.tiny_vae_name = "taew2_2.pth"

    def run_input_encoder(self):
        if self.input_info.task == "i2v":
            inputs = self._run_input_encoder_local_i2v()
        else:
            inputs = self._run_input_encoder_local_t2v()
        inputs["task"] = self.input_info.task
        return inputs

    def _run_warmup(self):
        for task in self.supported_tasks:
            super()._run_warmup(task)

    def _resolve_wan22_vae_paths(self):
        requested_vae_type = str(self.config.get("vae_type", "wan2.2")).lower()
        if requested_vae_type not in {"wan2.2", "mg_lightvae", "mg_lightvae_v2"}:
            raise ValueError(f"Unsupported wan2.2 vae_type: {requested_vae_type}")

        if requested_vae_type == "wan2.2":
            decoder_filename = "Wan2.2_VAE.pth"
            resolved_vae_type = "wan2.2"
            default_pruning_rate = None
        elif requested_vae_type == "mg_lightvae":
            decoder_filename = "MG-LightVAE.pth"
            resolved_vae_type = "mg_lightvae"
            default_pruning_rate = 0.5
        else:
            decoder_filename = "MG-LightVAE_v2.pth"
            resolved_vae_type = "mg_lightvae"
            default_pruning_rate = 0.75

        decoder_path = self._component_checkpoint("vae_path", decoder_filename)
        teacher_encoder_path = decoder_path if resolved_vae_type == "wan2.2" else self._component_checkpoint("lightvae_encoder_vae_pth", "Wan2.2_VAE.pth")

        return {
            "vae_path": decoder_path,
            "vae_type": resolved_vae_type,
            "lightvae_pruning_rate": self.config.get("lightvae_pruning_rate", default_pruning_rate),
            "lightvae_encoder_vae_pth": teacher_encoder_path,
        }

    def _build_wan22_vae_config(self, vae_offload):
        vae_device = torch.device("cpu") if vae_offload else torch.device(AI_DEVICE)
        resolved_paths = self._resolve_wan22_vae_paths()
        return {
            "vae_path": resolved_paths["vae_path"],
            "device": vae_device,
            "parallel": self.get_vae_parallel(),
            "use_tiling": self.config.get("use_tiling_vae", False),
            "cpu_offload": vae_offload,
            "dtype": GET_DTYPE(),
            "load_from_rank0": False,
            "vae_type": resolved_paths["vae_type"],
            "lightvae_pruning_rate": resolved_paths["lightvae_pruning_rate"],
            "lightvae_encoder_vae_pth": resolved_paths["lightvae_encoder_vae_pth"],
            "dummy_model": self.config.get("dummy_model", False),
        }

    def load_vae_encoder(self):
        vae_offload = self.config.get("vae_cpu_offload", self.config.get("cpu_offload", False))
        return self.vae_cls(**self._build_wan22_vae_config(vae_offload))

    def load_vae_decoder(self):
        vae_offload = self.config.get("vae_cpu_offload", self.config.get("cpu_offload", False))
        if self.config.get("use_tae", False):
            return self.load_tiny_vae_decoder()
        decoder = self.vae_cls(**self._build_wan22_vae_config(vae_offload))
        return self._configure_vae_compile(decoder, components=("decoder",))

    def get_warmup_image_encoder_output(self, latent_shape):
        if self.input_info.task == "t2v":
            return None

        _, stride_h, stride_w = self.config["vae_stride"]
        first_frame = torch.zeros(
            3,
            1,
            latent_shape[-2] * stride_h,
            latent_shape[-1] * stride_w,
            device=AI_DEVICE,
        )
        return {
            "clip_encoder_out": self.run_image_encoder(first_frame[:, 0].unsqueeze(0)) if self.config.get("use_image_encoder", False) else None,
            "vae_encoder_out": self.get_vae_encoder_output(first_frame),
        }

    def _aligned_image_size(self, image):
        target_height, target_width = self.get_target_size()
        area = target_height * target_width
        dh = self.config.patch_size[1] * self.config.vae_stride[1]
        dw = self.config.patch_size[2] * self.config.vae_stride[2]
        ratio = image.width / image.height
        width = (area * ratio) ** 0.5
        height = area / width

        # Fit the area budget from each axis and keep the closer aspect ratio.
        w1 = int(width // dw * dw)
        h1 = area // w1 // dh * dh
        h2 = int(height // dh * dh)
        w2 = area // h2 // dw * dw
        ratio1, ratio2 = w1 / h1, w2 / h2
        if max(ratio / ratio1, ratio1 / ratio) < max(ratio / ratio2, ratio2 / ratio):
            return w1, h1
        return w2, h2

    @ProfilingContext4DebugL1(
        "Run VAE Encoder",
        recorder_mode=GET_RECORDER_MODE(),
        metrics_func=monitor_cli.lightx2v_run_vae_encoder_image_duration,
        metrics_labels=["Wan22DenseRunner"],
    )
    def run_vae_encoder(self, img):
        ow, oh = self._aligned_image_size(img)
        scale = max(ow / img.width, oh / img.height)
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)

        # center-crop
        x1 = (img.width - ow) // 2
        y1 = (img.height - oh) // 2
        img = img.crop((x1, y1, x1 + ow, y1 + oh))
        assert img.width == ow and img.height == oh

        # to tensor
        img = TF.to_tensor(img).sub_(0.5).div_(0.5).to(AI_DEVICE).unsqueeze(1)
        vae_encoder_out = self.get_vae_encoder_output(img)
        latent_w, latent_h = ow // self.config["vae_stride"][2], oh // self.config["vae_stride"][1]
        latent_shape = self.get_latent_shape_with_lat_hw(latent_h, latent_w)
        return vae_encoder_out, latent_shape

    def get_vae_encoder_output(self, img):
        transient = self.config.get("lazy_load", False) or self.config.get("unload_modules", False)
        if transient:
            self.vae_encoder = self._configure_vae_compile(self.load_vae_encoder(), components=("encoder",))
        try:
            return self.vae_encoder.encode(img.unsqueeze(0).to(device=AI_DEVICE, dtype=GET_DTYPE()))
        finally:
            if transient:
                del self.vae_encoder
                self.maybe_empty_cache()


@RUNNER_REGISTER("lingbot_world")
class LingbotRunner(Wan22MoeRunner):
    def __init__(self, config):
        super().__init__(config)
        self.control_type = config.get("control_type", "cam")

    def load_image_encoder(self):
        if self.config.get("use_image_encoder", True):
            return super().load_image_encoder()
        return None

    def load_transformer(self):
        if self.config.get("dynamic_multimodel", False):
            model_struct = MultiModelStruct([None, None], self.config)
            model_struct.low_noise_model_path = self.low_noise_model_path
            model_struct.high_noise_model_path = self.high_noise_model_path
            model_struct.init_device = self.init_device
            return model_struct

        high_model_kwargs = {
            "model_path": self.high_noise_model_path,
            "config": self.config,
            "device": self.init_device,
            "model_type": "wan2.2_moe_high_noise",
        }
        low_model_kwargs = {
            "model_path": self.low_noise_model_path,
            "config": self.config,
            "device": self.init_device,
            "model_type": "wan2.2_moe_low_noise",
        }
        lora_configs = self.config.get("lora_configs")
        model_struct = MultiModelStruct([None, None], self.config)
        try:
            if not lora_configs:
                model_struct.model[0] = WanLingbotModel(**high_model_kwargs)
                model_struct.model[1] = WanLingbotModel(**low_model_kwargs)
            else:
                model_struct.model[0] = build_wan_model_with_lora(
                    WanLingbotModel,
                    self.config,
                    high_model_kwargs,
                    lora_configs,
                    model_type="high_noise_model",
                )
                model_struct.model[1] = build_wan_model_with_lora(
                    WanLingbotModel,
                    self.config,
                    low_model_kwargs,
                    lora_configs,
                    model_type="low_noise_model",
                )
        except BaseException as error:
            if self.config.get("cpu_offload_numa", False):
                try:
                    model_struct.close_numa_cpu_weights()
                except BaseException as cleanup_error:
                    error.add_note(f"NUMA model construction cleanup also failed: {cleanup_error!r}")
            raise
        return model_struct

    @staticmethod
    def _se3_inverse(T: torch.Tensor) -> torch.Tensor:
        rot = T[:, :3, :3]
        trans = T[:, :3, 3:]
        rot_inv = rot.transpose(-1, -2)
        trans_inv = -torch.bmm(rot_inv, trans)
        out = torch.eye(4, device=T.device, dtype=T.dtype)[None].repeat(T.shape[0], 1, 1)
        out[:, :3, :3] = rot_inv
        out[:, :3, 3:] = trans_inv
        return out

    def _compute_relative_poses(self, c2ws: torch.Tensor) -> torch.Tensor:
        ref_w2c = self._se3_inverse(c2ws[:1])
        rel = torch.matmul(ref_w2c, c2ws)
        rel[0] = torch.eye(4, device=c2ws.device, dtype=c2ws.dtype)
        if rel.shape[0] > 1:
            rel[1:] = torch.bmm(self._se3_inverse(rel[:-1]), rel[1:])
        trans = rel[:, :3, 3]
        max_norm = torch.norm(trans, dim=-1).max()
        if max_norm > 0:
            rel[:, :3, 3] = trans / max_norm
        return rel

    def _build_plucker_embedding(self, c2ws: torch.Tensor, Ks: torch.Tensor, height: int, width: int, only_rays_d: bool) -> torch.Tensor:
        n_frames = c2ws.shape[0]
        y_range = torch.arange(height, device=c2ws.device, dtype=c2ws.dtype)
        x_range = torch.arange(width, device=c2ws.device, dtype=c2ws.dtype)
        gy, gx = torch.meshgrid(y_range, x_range, indexing="ij")
        grid = torch.stack([gx, gy], dim=-1).view(1, -1, 2).repeat(n_frames, 1, 1) + 0.5

        fx, fy, cx, cy = Ks.chunk(4, dim=-1)
        i = grid[..., 0]
        j = grid[..., 1]
        zs = torch.ones_like(i)
        xs = (i - cx) / fx * zs
        ys = (j - cy) / fy * zs
        directions = torch.stack([xs, ys, zs], dim=-1)
        directions = directions / directions.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        rays_d = directions @ c2ws[:, :3, :3].transpose(-1, -2)

        if only_rays_d:
            emb = rays_d
            channels = 3
        else:
            rays_o = c2ws[:, :3, 3][:, None, :].expand_as(rays_d)
            emb = torch.cat([rays_o, rays_d], dim=-1)
            channels = 6
        return emb.view(n_frames, height, width, channels)

    @staticmethod
    def _get_Ks_transformed(Ks: torch.Tensor, height_org: int, width_org: int, height_resize: int, width_resize: int, height_final: int, width_final: int) -> torch.Tensor:
        fx, fy, cx, cy = Ks.chunk(4, dim=-1)
        scale_x = width_resize / width_org
        scale_y = height_resize / height_org
        fx_resize = fx * scale_x
        fy_resize = fy * scale_y
        cx_resize = cx * scale_x
        cy_resize = cy * scale_y
        crop_offset_x = (width_resize - width_final) / 2
        crop_offset_y = (height_resize - height_final) / 2
        Ks_out = torch.zeros_like(Ks)
        Ks_out[:, 0:1] = fx_resize
        Ks_out[:, 1:2] = fy_resize
        Ks_out[:, 2:3] = cx_resize - crop_offset_x
        Ks_out[:, 3:4] = cy_resize - crop_offset_y
        return Ks_out

    @staticmethod
    def _interp_c2ws_to_latf(c2ws_np: np.ndarray, lat_f: int) -> np.ndarray:
        src_n = c2ws_np.shape[0]
        if src_n == lat_f:
            return c2ws_np
        src_idx = np.linspace(0.0, src_n - 1, src_n)
        tgt_idx = np.linspace(0.0, src_n - 1, lat_f)
        src_rot = c2ws_np[:, :3, :3]
        src_trans = c2ws_np[:, :3, 3]
        trans_interp = interp1d(src_idx, src_trans, axis=0, kind="linear", bounds_error=False, fill_value="extrapolate")
        tgt_trans = trans_interp(tgt_idx)

        rot = Rotation.from_matrix(src_rot)
        quats = rot.as_quat().copy()
        for i in range(1, len(quats)):
            if np.dot(quats[i], quats[i - 1]) < 0:
                quats[i] = -quats[i]
        rot = Rotation.from_quat(quats)
        slerp = Slerp(src_idx, rot)
        tgt_rot = slerp(tgt_idx).as_matrix()

        out = np.zeros((lat_f, 4, 4), dtype=np.float32)
        out[:, :3, :3] = tgt_rot
        out[:, :3, 3] = tgt_trans
        out[:, 3, 3] = 1.0
        return out

    def _build_lingbot_dit_cond_dict(self, action_path: str) -> dict:
        if not action_path:
            return {}
        poses_path = os.path.join(action_path, "poses.npy")
        intrinsics_path = os.path.join(action_path, "intrinsics.npy")
        if not (os.path.isfile(poses_path) and os.path.isfile(intrinsics_path)):
            logger.warning("lingbot action path missing poses.npy or intrinsics.npy: {}", action_path)
            return {}

        lat_f = self.input_info.latent_shape[1]
        lat_h = self.input_info.latent_shape[2]
        lat_w = self.input_info.latent_shape[3]
        height = lat_h * self.config["vae_stride"][1]
        width = lat_w * self.config["vae_stride"][2]

        c2ws_np = np.load(poses_path).astype(np.float32)
        if c2ws_np.ndim != 3 or c2ws_np.shape[1:] != (4, 4):
            logger.warning("unexpected poses.npy shape: {}", c2ws_np.shape)
            return {}
        len_c2ws = ((len(c2ws_np) - 1) // 4) * 4 + 1
        frame_num = min(self.get_num_frames(), len_c2ws)
        c2ws_np = c2ws_np[:frame_num]
        c2ws_np = self._interp_c2ws_to_latf(c2ws_np, lat_f)
        c2ws = torch.from_numpy(c2ws_np).to(torch.device(AI_DEVICE))
        c2ws = self._compute_relative_poses(c2ws)

        Ks_np = np.load(intrinsics_path).astype(np.float32)
        if Ks_np.ndim == 1:
            Ks_np = Ks_np.reshape(1, -1)
        if Ks_np.shape[0] > 1:
            Ks_np = Ks_np[:frame_num]
            ks_idx = np.clip(np.round(np.linspace(0, Ks_np.shape[0] - 1, lat_f)).astype(np.int64), 0, Ks_np.shape[0] - 1)
            Ks_np = Ks_np[ks_idx]
        else:
            Ks_np = np.repeat(Ks_np, lat_f, axis=0)
        Ks = torch.from_numpy(Ks_np).to(torch.device(AI_DEVICE))
        Ks = self._get_Ks_transformed(Ks, height_org=480, width_org=832, height_resize=height, width_resize=width, height_final=height, width_final=width)

        action_tensor = None
        action_file = os.path.join(action_path, "action.npy")
        if self.control_type == "act" and os.path.isfile(action_file):
            action_np = np.load(action_file).astype(np.float32)
            if action_np.ndim == 1:
                action_np = action_np[:, None]
            action_np = action_np[:frame_num]
            action_np = action_np[::4]
            if action_np.shape[0] != lat_f:
                idx = np.clip(np.round(np.linspace(0, action_np.shape[0] - 1, lat_f)).astype(np.int64), 0, action_np.shape[0] - 1)
                action_np = action_np[idx]
            action_tensor = torch.from_numpy(action_np).to(torch.device(AI_DEVICE))

        # Build pixel-space plucker embeddings:
        #   [lat_f, H_pix, W_pix, base_c]
        # Then pack with:
        #   rearrange 'f (h c1) (w c2) c -> (f h w) (c c1 c2)'
        # where c1 = H_pix//lat_h and c2 = W_pix//lat_w.
        plucker_pix = self._build_plucker_embedding(c2ws, Ks, height, width, only_rays_d=action_tensor is not None)
        base_c = plucker_pix.shape[-1]
        pix_c1 = height // lat_h
        pix_c2 = width // lat_w
        action_c = None if action_tensor is None else int(action_tensor.shape[-1])
        logger.info(
            "[lingbot] pack: lat_f={} lat_h={} lat_w={} height={} width={} pix_c1={} pix_c2={} base_c={} action_c={}",
            lat_f,
            lat_h,
            lat_w,
            height,
            width,
            pix_c1,
            pix_c2,
            base_c,
            action_c,
        )

        # [lat_f, lat_h, pix_c1, lat_w, pix_c2, base_c] ->
        # [lat_f, lat_h, lat_w, base_c, pix_c1, pix_c2] ->
        # [lat_f*lat_h*lat_w, base_c*pix_c1*pix_c2] ->
        # [1, C_total, lat_f, lat_h, lat_w]
        plucker_pix = plucker_pix.reshape(lat_f, lat_h, pix_c1, lat_w, pix_c2, base_c)
        plucker_pix = plucker_pix.permute(0, 1, 3, 5, 2, 4).contiguous()
        c2ws_plucker_tokens = plucker_pix.reshape(lat_f * lat_h * lat_w, base_c * pix_c1 * pix_c2)
        plucker = c2ws_plucker_tokens.unsqueeze(0).reshape(1, lat_f, lat_h, lat_w, -1).permute(0, 4, 1, 2, 3).contiguous()

        if action_tensor is not None:
            # action_tensor: [lat_f, action_c], where action_c in act-mode should make total control_dim match
            # lingbot-world (base_c=3 when only_rays_d=True).
            action_c = action_tensor.shape[-1]
            # Expand without building full pixel tensor:
            # action values are constant over pixel blocks, matching lingbot-world repeat/rearrange.
            action_pix = action_tensor[:, None, None, None, None, :].repeat(1, lat_h, pix_c1, lat_w, pix_c2, 1)
            # [lat_f, lat_h, pix_c1, lat_w, pix_c2, action_c] ->
            # [lat_f, lat_h, lat_w, action_c, pix_c1, pix_c2]
            action_pix = action_pix.permute(0, 1, 3, 5, 2, 4).contiguous()
            action_tokens = action_pix.reshape(lat_f * lat_h * lat_w, action_c * pix_c1 * pix_c2)
            action_emb = action_tokens.unsqueeze(0).reshape(1, lat_f, lat_h, lat_w, -1).permute(0, 4, 1, 2, 3).contiguous()
            plucker = torch.cat([plucker, action_emb], dim=1)

        logger.info(
            "[lingbot] built dit_cond_dict c2ws_plucker_emb: shape={} dtype={} (action_tensor={})",
            tuple(plucker.shape),
            plucker.dtype,
            action_tensor is not None,
        )
        # LightX2V pipeline is mostly batch-less in internal tensors.
        # Keep `c2ws_plucker_emb` batch-less here; WanPreInfer will unsqueeze if needed.
        plucker_no_batch = plucker.squeeze(0).contiguous()
        logger.info("[lingbot] c2ws_plucker_emb returned batch-less shape={}", tuple(plucker_no_batch.shape))
        return {"c2ws_plucker_emb": plucker_no_batch.to(GET_DTYPE())}

    def get_encoder_output_i2v(self, clip_encoder_out, vae_encoder_out, text_encoder_output, img=None):
        out = super().get_encoder_output_i2v(clip_encoder_out, vae_encoder_out, text_encoder_output, img)
        # `infer.py` passes `--action_path` CLI arg; runner also historically used `pose` as a generic path.
        action_path = getattr(self.input_info, "action_path", "") or getattr(self.input_info, "pose", "")
        if action_path:
            logger.info(
                "[lingbot] using action/pose path: {}",
                action_path,
            )
            out["image_encoder_output"]["dit_cond_dict"] = self._build_lingbot_dit_cond_dict(action_path)
        return out
