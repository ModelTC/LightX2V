import json
from contextlib import contextmanager
from pathlib import Path

import torch
from diffusers import ZImagePipeline
from peft import LoraConfig, get_peft_model

from lightx2v_train.model_capabilities import OPSDCapability
from lightx2v_train.model_zoo.base import BaseModel
from lightx2v_train.utils.registry import MODEL_REGISTER
from lightx2v_train.utils.utils import check_val_is_enabled

from .capability_adapters import ZImageOPSDCapability
from .condition_encoder import ZImageConditionEncoder


@MODEL_REGISTER("z_image_turbo")
class ZImageTurboModel(BaseModel):
    """One frozen Z-Image backbone with student and EMA teacher PEFT adapters."""

    lora_targets = (
        "feed_forward.w1",
        "feed_forward.w2",
        "feed_forward.w3",
        "attention.to_k",
        "attention.to_q",
        "attention.to_v",
        "attention.to_out.0",
    )

    def register_capabilities(self):
        super().register_capabilities()
        self.capabilities.register(OPSDCapability, ZImageOPSDCapability(self))

    def load_components(self, *, load_transformer, load_vae, load_condition_encoder):
        if not (load_transformer and load_condition_encoder):
            raise ValueError("Z-Image-Turbo D-OPSD requires the transformer and online condition encoders.")
        dtypes = (self.running_dtype, self.transformer_param_dtype, self.latent_dtype, self.text_encoder_dtype)
        if any(dtype != torch.bfloat16 for dtype in dtypes):
            raise ValueError("Z-Image-Turbo D-OPSD requires bf16 for running_dtype, transformer_param_dtype, latent_dtype and text_encoder_dtype.")

        config = self.config["model"]
        model_path = config["pretrained_model_name_or_path"]
        # Initialize adapters on the FP32 CPU model before casting to training precision.
        self.pipeline = ZImagePipeline.from_pretrained(
            model_path,
            local_files_only=True,
            low_cpu_mem_usage=False,
            **({} if load_vae else {"vae": None}),
        )
        # Some Diffusers tokenizer loads omit the model's chat template.
        if not self.pipeline.tokenizer.chat_template:
            path = Path(model_path) / "tokenizer" / "tokenizer_config.json"
            self.pipeline.tokenizer.chat_template = json.loads(path.read_text())["chat_template"]
        self.transformer = self.pipeline.transformer.requires_grad_(False)
        self.latent_channels = self.transformer.in_channels
        self.vae = self.pipeline.vae
        if self.vae is not None:
            # Training needs only latent geometry. Validation may offload the decoder between samples.
            resident = check_val_is_enabled(self.config) and not self.config["inference"].get("vae_cpu_offload", False)
            self.vae.requires_grad_(False).eval().to(device=self.device if resident else "cpu", dtype=self.vae_dtype)
            self.vae_config = self.vae.config

        self.condition_encoder = ZImageConditionEncoder(self.pipeline.text_encoder, self.pipeline.tokenizer, config["vlm_path"], self.device, self.text_encoder_dtype)

    def denoiser_module(self):
        return self.transformer

    @torch.no_grad()
    def encode_inference_condition(self, sample, *, is_negative=False):
        if is_negative:
            raise ValueError("Z-Image-Turbo D-OPSD validation requires enable_cfg=false.")
        condition = sample["conditioning"]
        role = condition.get("role", "student")
        prompts = [condition["prompt"]]
        if role in {"base", "student"}:
            return self.condition_encoder.encode_student(prompts)
        if role != "teacher":
            raise ValueError(f"Unknown Z-Image adapter {role!r}.")
        image = sample["inputs"]["target_pixel_values"]
        images = image.unsqueeze(0).to(device=self.device, dtype=self.text_encoder_dtype)
        return self.condition_encoder.encode_teacher(prompts, images)

    @torch.no_grad()
    def prepare_infer_latents(self, height, width, generator=None, *, batch_size=1):
        return self.pipeline.prepare_latents(
            batch_size=batch_size,
            num_channels_latents=self.latent_channels,
            height=height,
            width=width,
            dtype=self.latent_dtype,
            device=self.device,
            generator=generator,
            latents=None,
        )

    @torch.no_grad()
    def decode_latent(self, latent):
        if self.vae is None:
            raise RuntimeError("Z-Image inference requires a loaded VAE.")
        latent = latent.to(device=self.vae.device, dtype=self.vae.dtype)
        latent = latent / self.vae.config.scaling_factor + self.vae.config.shift_factor
        image = self.vae.decode(latent, return_dict=False)[0]
        return self.pipeline.image_processor.postprocess(image, output_type="pil")

    def add_lora(self, rank, alpha, target_modules, *, rank_pattern=None, alpha_pattern=None):
        config = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            init_lora_weights="gaussian",
            target_modules=list(self.lora_targets) if target_modules is None else target_modules,
            rank_pattern=rank_pattern or {},
            alpha_pattern=alpha_pattern or {},
        )
        self.transformer = get_peft_model(self.transformer, config, adapter_name="student")
        self.transformer.add_adapter("teacher", config)
        self.transformer.set_adapter("student")
        self.transformer.to(device=self.device, dtype=self.transformer_param_dtype)
        self.pipeline.transformer = self.transformer
        # Parameter references are stable after single-rank PEFT wrapping and device placement.
        self._adapter_pairs = self._pair_adapters()
        with torch.no_grad():
            for student, teacher in self._adapter_pairs.values():
                teacher.copy_(student)

    def _pair_adapters(self):
        params = dict(self.transformer.named_parameters())
        pairs = {name: (student, params[name.replace(".student.", ".teacher.")]) for name, student in params.items() if ".student." in name}
        if not pairs or len(pairs) != sum(".teacher." in name for name in params):
            raise RuntimeError("Expected a paired teacher adapter for every student parameter.")
        return pairs

    def adapter_pairs(self):
        return self._adapter_pairs

    def set_lora_trainable(self):
        self.transformer.set_adapter("student")
        self.transformer.train().requires_grad_(False)
        for student, _ in self._adapter_pairs.values():
            student.requires_grad_(True)

    @contextmanager
    def use_adapter(self, role):
        if role == "student":
            yield
            return
        if role not in {"base", "teacher"}:
            raise ValueError(f"Unknown Z-Image adapter {role!r}.")
        # PEFT changes requires_grad on switches. Restore the student before checkpoint recomputation.
        try:
            with torch.no_grad():
                if role == "base":
                    with self.transformer.disable_adapter():
                        yield
                    return
                self.transformer.set_adapter("teacher")
                for _, teacher in self._adapter_pairs.values():
                    teacher.requires_grad_(False)
                yield
        finally:
            self.transformer.set_adapter("student")
