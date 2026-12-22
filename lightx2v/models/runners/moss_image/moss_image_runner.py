import os
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from PIL import Image
from diffusers import AutoencoderKLFlux2
from loguru import logger
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModel, AutoTokenizer

from lightx2v.models.networks.lora_adapter import LoraAdapter
from lightx2v.models.networks.moss_image.model import MossImageModel
from lightx2v.models.runners.default_runner import DefaultRunner
from lightx2v.models.schedulers.moss_image.scheduler import MossImageScheduler
from lightx2v.utils.envs import GET_DTYPE, GET_SENSITIVE_DTYPE
from lightx2v.utils.image_io import save_image
from lightx2v.utils.profiler import ProfilingContext4DebugL1
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v.utils.utils import is_main_process
from lightx2v_platform.base.global_var import AI_DEVICE


@RUNNER_REGISTER("moss_image")
class MossImageRunner(DefaultRunner):
    def __init__(self, config):
        for option in ("lazy_load", "unload_modules", "cfg_parallel", "tensor_parallel", "dit_quantized"):
            if config.get(option, False):
                raise ValueError(f"MOSS-Image does not support {option}")
        if config.get("cpu_offload", False) and config["offload_granularity"] != "model":
            raise ValueError("MOSS-Image supports model-level CPU offload")
        if config.get("seq_parallel", False) and config["num_heads"] % config["parallel"]["seq_p_size"]:
            raise ValueError("seq_p_size must divide the number of MOSS attention heads")
        self.cpu_offload = config.get("cpu_offload", False)
        super().__init__(config)

    def create_input_info(self, request_data):
        info = super().create_input_info(request_data)
        if len(info.size) != 2 or any(n <= 0 or n % 16 for n in info.size):
            raise ValueError("size must be [height, width] in positive multiples of 16")
        height, width = info.size
        info.latent_shape = (1, self.config["latent_channels"], height // 16, width // 16)
        return info

    def init_scheduler(self):
        self.scheduler = MossImageScheduler(self.config)

    def load_model(self):
        root = self.config["model_path"]
        self.tokenizer = AutoTokenizer.from_pretrained(os.path.join(root, "tokenizer"))
        self.text_encoder = AutoModel.from_pretrained(os.path.join(root, "text_encoder"), dtype=GET_DTYPE()).eval().to(self.init_device)
        self.model = MossImageModel(os.path.join(root, "transformer"), self.config, self.init_device)
        if loras := self.config.get("lora_configs"):
            LoraAdapter(self.model).apply_lora(loras)
        self.vae = AutoencoderKLFlux2.from_pretrained(os.path.join(root, "vae"), torch_dtype=GET_SENSITIVE_DTYPE()).eval().to(self.init_device)

    @contextmanager
    def _on_device(self, module):
        if not self.cpu_offload:
            yield
            return
        try:
            if module is self.model:
                module.to_cuda()
            else:
                module.to(AI_DEVICE)
            yield
        finally:
            if module is self.model:
                module.to_cpu()
            else:
                module.to("cpu")

    def _encode(self, prompt):
        text = self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
        tokens = self.tokenizer(text, return_tensors="pt")
        if tokens.input_ids.shape[1] > 4096:
            raise ValueError("MOSS-Image prompt exceeds 4096 tokens including the chat template")
        return self.text_encoder(**tokens.to(AI_DEVICE), use_cache=False, return_dict=True).last_hidden_state[0]

    @ProfilingContext4DebugL1("Run Text Encoder")
    def run_text_encoder(self):
        with self._on_device(self.text_encoder):
            embeddings = {"positive": self._encode(self.input_info.prompt)}
            if self.config["enable_cfg"]:
                embeddings["negative"] = self._encode(self.input_info.negative_prompt)
            return embeddings

    @ProfilingContext4DebugL1("Run VAE Decoder")
    def run_vae_decoder(self, latents):
        with self._on_device(self.vae):
            bn = self.vae.bn
            std = (bn.running_var + self.vae.config.batch_norm_eps).sqrt()
            z = latents.to(self.vae.dtype) * std.view(1, -1, 1, 1) + bn.running_mean.view(1, -1, 1, 1)
            image = self.vae.decode(F.pixel_shuffle(z, 2), return_dict=False)[0]
            return (image.float() / 2 + 0.5).clamp(0, 1)

    # Optional attention imports can disable upstream's cuDNN SDPA dispatch.
    @sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])
    def _generate(self, info, *, warmup=False):
        self.input_info = info
        self.get_video_segment_num()
        try:
            self.check_stop()
            contexts = self.run_text_encoder()
            self.scheduler.prepare(info)
            with self._on_device(self.model):
                self.inputs = {key: self.model.pre_infer.condition(self.model.pre_weight, context) for key, context in contexts.items()}
                if warmup:
                    self.scheduler.infer_steps = 1
                latents = self.run_segment()
            return self.run_vae_decoder(latents)
        finally:
            self.end_run()

    @torch.inference_mode()
    def run_warmup(self):
        info = self.create_input_info({"task": "t2i"})
        if not info.prompt:
            info.prompt = "A mountain lake in the morning sun."
        logger.info("Warming up MOSS-Image at {}", info.size)
        with torch.random.fork_rng(devices=[getattr(torch, AI_DEVICE).current_device()], device_type=AI_DEVICE):
            self._generate(info, warmup=True)

    @torch.inference_mode()
    def run_pipeline(self, input_info):
        images = self._generate(input_info)
        if input_info.return_result_tensor:
            return {"images": images}
        if is_main_process() and input_info.save_result_path:
            pixels = images[0].permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
            method = self.config.get("save_image_method", "pil")
            image = Image.fromarray(pixels) if method == "pil" else pixels[:, :, ::-1]
            save_image(image, input_info.save_result_path, method)
            self.record_output("image", input_info.save_result_path)
        return {"images": None}
