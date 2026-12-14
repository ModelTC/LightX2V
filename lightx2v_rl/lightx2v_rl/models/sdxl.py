"""Stable Diffusion XL Base epsilon prediction in ART's linear noise coordinates."""

from dataclasses import dataclass

import torch


@dataclass
class SDXLCondition:
    text: torch.Tensor
    pooled: torch.Tensor
    time_ids: torch.Tensor
    guidance_scale: float

    def select(self, rows):
        return SDXLCondition(self.text[rows], self.pooled[rows], self.time_ids[rows], self.guidance_scale)


class SDXL:
    def __init__(self, config, device):
        from diffusers import EulerDiscreteScheduler, StableDiffusionXLPipeline
        from peft import LoraConfig

        self.device = device
        self.dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[config.training.precision]
        self.sampling = config.sampling
        self.pipe = StableDiffusionXLPipeline.from_pretrained(
            config.model_path,
            variant="fp16",
            torch_dtype=self.dtype,
            use_safetensors=True,
            local_files_only=True,
            add_watermarker=False,
        ).to(device)
        # SDXL's original VAE needs fp32 decode for stable pixels.
        self.pipe.vae.to(torch.float32)
        self.transformer = self.pipe.unet
        for module in (self.transformer, self.pipe.text_encoder, self.pipe.text_encoder_2, self.pipe.vae):
            module.requires_grad_(False).eval()
        self.transformer.add_adapter(
            LoraConfig(
                r=config.training.lora_rank,
                lora_alpha=config.training.lora_alpha,
                target_modules=["to_q", "to_k", "to_v", "to_out.0"],
            )
        )
        # Keep the adapter and optimizer master weights in fp32 for AMP.
        for parameter in self.transformer.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.float()
        self.transformer.train()
        self.transformer.enable_gradient_checkpointing()
        self.scheduler = EulerDiscreteScheduler.from_config(self.pipe.scheduler.config)
        if self.scheduler.config.prediction_type != "epsilon":
            raise ValueError("SDXL ART requires an epsilon-prediction Euler schedule.")

    @torch.no_grad()
    def encode(self, prompts, *, guidance_scale=None):
        guidance_scale = self.sampling.guidance_scale if guidance_scale is None else guidance_scale
        use_cfg = guidance_scale > 1
        positive, negative, pooled, negative_pooled = self.pipe.encode_prompt(
            prompts,
            device=self.device,
            do_classifier_free_guidance=use_cfg,
        )
        size = (self.sampling.height, self.sampling.width)
        time = (
            self.pipe._get_add_time_ids(
                size,
                (0, 0),
                size,
                dtype=self.dtype,
                text_encoder_projection_dim=self.pipe.text_encoder_2.config.projection_dim,
            )
            .to(self.device)
            .expand(len(prompts), -1)
        )
        if use_cfg:
            return SDXLCondition(
                torch.stack((negative, positive), dim=1),
                torch.stack((negative_pooled, pooled), dim=1),
                time[:, None].expand(-1, 2, -1),
                guidance_scale,
            )
        return SDXLCondition(positive[:, None], pooled[:, None], time[:, None], guidance_scale)

    def schedule(self, steps):
        self.scheduler.set_timesteps(steps, device=self.device)
        # SDXL Euler uses z = x0 + sigma*eps. Dividing z by (1+sigma)
        # gives a linear interpolation at t = sigma/(1+sigma).
        sigmas = self.scheduler.sigmas.to(device=self.device, dtype=torch.float32)
        return self.scheduler.timesteps, sigmas, sigmas / (1 + sigmas), float(self.scheduler.init_noise_sigma)

    def _predict_epsilon(self, unet, scaled, timestep, text, pooled, time_ids):
        with torch.autocast("cuda", dtype=self.dtype):
            return unet(
                scaled.to(self.dtype),
                timestep,
                encoder_hidden_states=text,
                added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids},
                return_dict=False,
            )[0].float()

    def epsilon(self, z, timestep, sigma, condition, learner=None, *, detach_uncond=False):
        unet = self.transformer if learner is None else learner
        copies = condition.text.shape[1]
        scaled = z / (1 + sigma.square()).sqrt()[:, None, None, None]
        if copies == 2 and detach_uncond:
            # Use the same weights without registering this forward with DDP.
            with torch.no_grad():
                negative = self._predict_epsilon(
                    self.transformer,
                    scaled,
                    timestep,
                    condition.text[:, 0],
                    condition.pooled[:, 0],
                    condition.time_ids[:, 0],
                )
            positive = self._predict_epsilon(
                unet,
                scaled,
                timestep,
                condition.text[:, 1],
                condition.pooled[:, 1],
                condition.time_ids[:, 1],
            )
            return negative + condition.guidance_scale * (positive - negative)
        result = self._predict_epsilon(
            unet,
            scaled.repeat_interleave(copies, dim=0),
            timestep.repeat_interleave(copies),
            condition.text.flatten(0, 1),
            condition.pooled.flatten(0, 1),
            condition.time_ids.flatten(0, 1),
        )
        if copies == 2:
            negative, positive = result[::2], result[1::2]
            return negative + condition.guidance_scale * (positive - negative)
        return result

    @staticmethod
    def velocity(z, sigma, epsilon):
        return (1 + sigma[:, None, None, None]) * epsilon - z

    @torch.no_grad()
    def decode(self, endpoints, *, floating_pixels=False):
        images = []
        for z in endpoints.split(1):
            pixels = self.pipe.vae.decode(z / self.pipe.vae.config.scaling_factor, return_dict=False)[0]
            output_type = "pt" if floating_pixels else "pil"
            images.extend(self.pipe.image_processor.postprocess(pixels.float(), output_type=output_type))
        if floating_pixels:
            return [image.cpu() for image in images]
        return images

    def save_adapter(self, path):
        from peft import get_peft_model_state_dict

        self.pipe.save_lora_weights(
            path,
            unet_lora_layers=get_peft_model_state_dict(self.transformer),
            unet_lora_adapter_metadata=self.transformer.peft_config["default"].to_dict(),
        )
