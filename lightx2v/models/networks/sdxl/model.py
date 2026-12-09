from pathlib import Path

import torch
from transformers import CLIPTokenizerFast

from lightx2v.models.networks.base_model import BaseTransformerModel
from lightx2v.models.schedulers.sdxl.euler import SDXLEulerScheduler

from .infer.text import CLIPTextInfer
from .infer.unet import SDXLUNetInfer
from .infer.vae import SDXLVAEInfer
from .weights.loader import SDXLWeights


class SDXLModel(BaseTransformerModel):
    def __init__(self, config, device):
        super().__init__(config["model_path"], config, device, model_type="sdxl")
        self._init_infer_class()
        self._init_weights()
        self._init_infer()

    def _init_infer_class(self):
        self.pre_infer_class = CLIPTextInfer
        self.transformer_infer_class = SDXLUNetInfer
        self.post_infer_class = SDXLVAEInfer

    def _init_weights_impl(self, weight_dict=None):
        if weight_dict is not None:
            raise NotImplementedError("SDXL loads its native checkpoint through model_path")
        self.weights = SDXLWeights(self.model_path, self.device)

    def _init_infer(self):
        root = Path(self.model_path)
        self.tokenizers = [CLIPTokenizerFast.from_pretrained(root / name, local_files_only=True) for name in ("tokenizer", "tokenizer_2")]
        self.text_infers = [self.pre_infer_class(self.weights.configs[name]) for name in ("text_encoder", "text_encoder_2")]
        self.transformer_infer = self.transformer_infer_class(self.weights.configs["unet"])
        self.post_infer = self.post_infer_class()

    @torch.no_grad()
    def infer(self, inputs):
        return self.transformer_infer.infer(self.weights.unet, **inputs)

    _infer_cond_uncond = infer

    def _seq_parallel_pre_process(self, pre_infer_out):
        raise NotImplementedError("SDXL supports single-device inference only")

    def _seq_parallel_post_process(self, x):
        raise NotImplementedError("SDXL supports single-device inference only")

    def encode(self, text):
        hidden, pooled = [], None
        for tokenizer, infer, w in zip(self.tokenizers, self.text_infers, (self.weights.text_encoder, self.weights.text_encoder_2)):
            ids = tokenizer([text], padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids.to(self.device)
            feature, pooled = infer.infer(w, ids)
            hidden.append(feature)
        return torch.cat(hidden, dim=-1), pooled

    @torch.no_grad()
    def generate(self, prompt, negative_prompt, seed, size, steps, cfg_scale):
        height, width = size
        if height % 64 or width % 64 or min(height, width) < 128:
            raise ValueError("SDXL height and width must be >=128 and divisible by 64")
        positive, pooled = self.encode(prompt)
        do_cfg = cfg_scale > 1
        if do_cfg and negative_prompt:
            negative, negative_pooled = self.encode(negative_prompt)
        else:
            negative, negative_pooled = torch.zeros_like(positive), torch.zeros_like(pooled)
        context = torch.cat((negative, positive)) if do_cfg else positive
        pooled = torch.cat((negative_pooled, pooled)) if do_cfg else pooled
        time_ids = torch.tensor([[height, width, 0, 0, height, width]], device=self.device, dtype=torch.float32).repeat(2 if do_cfg else 1, 1)
        schedule = SDXLEulerScheduler(self.weights.scheduler_config, steps, device=self.device)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        latents = torch.randn((1, 4, height // 8, width // 8), device=self.device, dtype=torch.float32, generator=generator)
        latents = latents * schedule.init_noise_sigma
        for i, t in enumerate(schedule.timesteps):
            model_input = schedule.scale_model_input(torch.cat((latents, latents)) if do_cfg else latents, i)
            noise = self.infer(dict(sample=model_input.to(torch.bfloat16), timestep=t, context=context, pooled=pooled, time_ids=time_ids)).float()
            if do_cfg:
                base, conditioned = noise.chunk(2)
                noise = base + cfg_scale * (conditioned - base)
            latents = schedule.step(noise, i, latents)
        decoded = self.post_infer.infer(self.weights.vae, latents.float() / self.weights.configs["vae"]["scaling_factor"])
        return (decoded / 2 + 0.5).clamp(0, 1)
