from contextlib import nullcontext
from pathlib import Path

import torch
from transformers import CLIPTokenizerFast

from lightx2v.models.networks.base_model import BaseTransformerModel
from lightx2v.models.schedulers.sdxl.euler import apply_guidance, prepare_latents, prepare_schedule
from lightx2v_platform.base.global_var import PLATFORM
from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER

from .infer.text import CLIPTextInfer
from .infer.unet import SDXLUNetInfer
from .infer.vae import SDXLVAEInfer
from .weights.loader import SDXLWeights


class SDXLModel(BaseTransformerModel):
    def __init__(self, config, device):
        super().__init__(config["model_path"], config, device, model_type="sdxl")
        platform = PLATFORM_DEVICE_REGISTER[PLATFORM]
        self.precision = getattr(platform, "native_precision", nullcontext)
        self.unet_ops = platform.sdxl_unet_ops() if hasattr(platform, "sdxl_unet_ops") else None
        self._init_infer_class()
        self._init_weights()
        self._init_infer()
        if hasattr(platform, "wrap_sdxl_unet"):
            self.transformer_infer = platform.wrap_sdxl_unet(self.transformer_infer, self.weights.unet)

    def _init_infer_class(self):
        self.pre_infer_class = CLIPTextInfer
        self.transformer_infer_class = SDXLUNetInfer
        self.post_infer_class = SDXLVAEInfer

    def _init_weights_impl(self, weight_dict=None):
        if weight_dict is not None:
            raise NotImplementedError("SDXL loads its native checkpoint through model_path")
        self.weights = SDXLWeights(self.model_path, self.device, self.unet_ops)

    def _init_infer(self):
        root = Path(self.model_path)
        self.tokenizers = [CLIPTokenizerFast.from_pretrained(root / name, local_files_only=True) for name in ("tokenizer", "tokenizer_2")]
        self.text_infers = [self.pre_infer_class(self.weights.configs[name]) for name in ("text_encoder", "text_encoder_2")]
        self.transformer_infer = self.transformer_infer_class(self.weights.configs["unet"])
        if self.unet_ops:
            self.packed_infer = self.transformer_infer_class(self.weights.configs["unet"], self.unet_ops)
        self.post_infer = self.post_infer_class()

    @torch.no_grad()
    def infer(self, inputs):
        if self.unet_ops and self.unet_ops.supports(inputs["sample"], inputs["context"]):
            return self.packed_infer.infer(self.weights.packed_unet, **inputs)
        return self.transformer_infer.infer(self.weights.unet, **inputs)

    _infer_cond_uncond = infer

    def _seq_parallel_pre_process(self, pre_infer_out):
        raise NotImplementedError("SDXL supports single-device inference only")

    def _seq_parallel_post_process(self, x):
        raise NotImplementedError("SDXL supports single-device inference only")

    def encode(self, prompt, prompt_2=None, clip_skip=0, max_length=None):
        texts = [prompt] if isinstance(prompt, str) else prompt
        second = prompt_2 or texts
        second = [second] if isinstance(second, str) else second
        if not texts or len(texts) != len(second):
            raise ValueError("Both CLIP encoders require the same nonzero number of prompts")
        hidden = []
        weights = (self.weights.text_encoder, self.weights.text_encoder_2)
        for tokenizer, infer, w, batch in zip(self.tokenizers, self.text_infers, weights, (texts, second)):
            ids = tokenizer(batch, padding="max_length", max_length=max_length or tokenizer.model_max_length, truncation=True, return_tensors="pt").input_ids.to(self.device)
            feature, pooled = infer.infer(w, ids, clip_skip)
            hidden.append(feature)
        return torch.cat(hidden, dim=-1), pooled

    def _negative_embeddings(self, request, positive, pooled):
        if request.negative_prompt_embeds is not None:
            return request.negative_prompt_embeds, request.negative_pooled_prompt_embeds
        # An explicit empty string is encoded, while an omitted prompt can use zeros.
        if request.negative_prompt is None and self.weights.force_zeros_for_empty_prompt:
            return torch.zeros_like(positive), torch.zeros_like(pooled)
        first = request.negative_prompt or ""
        second = request.negative_prompt_2 or first
        texts = [[text] * positive.shape[0] if isinstance(text, str) else text for text in (first, second)]
        return self.encode(*texts, max_length=positive.shape[1])

    def _text_conditioning(self, request, do_cfg):
        positive, pooled = request.prompt_embeds, request.pooled_prompt_embeds
        if positive is None:
            positive, pooled = self.encode(request.prompt, request.prompt_2, request.clip_skip)
        batch = positive.shape[0]
        if do_cfg:
            negative, negative_pooled = self._negative_embeddings(request, positive, pooled)
            if negative.shape != positive.shape or negative_pooled.shape != pooled.shape:
                raise ValueError("Positive and negative embeddings must have matching shapes")
            positive = torch.cat((negative.to(self.device), positive.to(self.device)))
            pooled = torch.cat((negative_pooled.to(self.device), pooled.to(self.device)))
        count = request.num_images_per_prompt
        context = positive.to(self.device, torch.bfloat16).repeat_interleave(count, dim=0)
        pooled = pooled.to(self.device, torch.bfloat16).repeat_interleave(count, dim=0)
        return context, pooled, batch * count

    def _time_ids(self, request, batch, do_cfg):
        original = request.original_size or request.size
        target = request.target_size or request.size
        positive = (*original, *(request.crops_coords_top_left or (0, 0)), *target)
        rows = [positive]
        if do_cfg:
            negative = positive
            if request.negative_original_size is not None and request.negative_target_size is not None:
                negative = (*request.negative_original_size, *(request.negative_crops_coords_top_left or (0, 0)), *request.negative_target_size)
            rows.insert(0, negative)
        # Match the pipeline's per-image ordering and text-embedding precision before FP32 projection.
        return torch.tensor(rows, device=self.device, dtype=torch.bfloat16).float().repeat(batch, 1)

    @torch.no_grad()
    def generate(self, request):
        with self.precision():
            height, width = request.size
            scale = self.config["cfg_scale"] if request.guidance_scale is None else request.guidance_scale
            steps = self.config["infer_steps"] if request.num_inference_steps is None else request.num_inference_steps
            do_cfg = scale > 1
            context, pooled, batch = self._text_conditioning(request, do_cfg)
            time_ids = self._time_ids(request, batch, do_cfg)
            scheduler, timesteps = prepare_schedule(self.weights.scheduler_config, request, steps, self.device)
            latents = prepare_latents(request, (batch, 4, height // 8, width // 8), self.device, scheduler.init_noise_sigma)
            # Text is constant across Euler steps. Never share projections across requests.
            cross_kv = None
            if self.unet_ops:
                cross_kv = self.unet_ops.request_cache(request, self.weights, len(timesteps), do_cfg, context)
            block_ops = None
            prepare = getattr(self.transformer_infer.attention, "prepare_block_ops", None)
            if prepare is not None and do_cfg and self.weights.force_zeros_for_empty_prompt:
                block_ops = prepare(request, context, self.weights.unet)
            for t in timesteps:
                model_input = scheduler.scale_model_input(torch.cat((latents, latents)) if do_cfg else latents, t)
                noise = self.infer(
                    {"sample": model_input.to(torch.bfloat16), "timestep": t, "context": context, "pooled": pooled, "time_ids": time_ids, "cross_kv": cross_kv, "block_ops": block_ops}
                ).float()
                if do_cfg:
                    noise = apply_guidance(noise, scale, request.guidance_rescale)
                latents = scheduler.step(noise, t, latents, return_dict=False)[0]
            del block_ops  # Release request-local projections before FP32 VAE decoding.
            if request.output_type == "latent":
                return latents
            decoded = self.post_infer.infer(self.weights.vae, latents.float() / self.weights.configs["vae"]["scaling_factor"])
            return (decoded / 2 + 0.5).clamp(0, 1)
