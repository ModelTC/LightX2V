"""Differentiable Z-Image-Turbo denoising with the official Diffusers components."""

import torch


class ZImageTurbo:
    def __init__(self, config, device):
        from diffusers import ZImagePipeline
        from peft import LoraConfig

        self.device = device
        self.sampling = config.sampling
        self.dtype = torch.bfloat16
        self.pipe = ZImagePipeline.from_pretrained(config.model_path, torch_dtype=self.dtype, local_files_only=True).to(device)
        self.transformer = self.pipe.transformer
        for module in (self.transformer, self.pipe.text_encoder, self.pipe.vae):
            module.requires_grad_(False).eval()
        self.transformer.add_adapter(
            LoraConfig(
                r=config.training.lora_rank,
                lora_alpha=config.training.lora_alpha,
                target_modules=["to_q", "to_k", "to_v", "to_out.0"],
            )
        )
        # The frozen model stays in evaluation mode throughout rollout and replay.
        self.transformer.eval()
        self.transformer.enable_gradient_checkpointing()
        self.sigmas = self.schedule(self.sampling.steps)

    def schedule(self, steps):
        scheduler = self.pipe.scheduler
        if scheduler.config.use_dynamic_shifting or scheduler.config.num_train_timesteps != 1000:
            raise ValueError("Expected the Z-Image-Turbo fixed-shift scheduler with 1000 training timesteps.")
        scheduler.sigma_min = 0.0
        # The official pipeline adds a zero-to-zero Euler step. Request one
        # extra time point and retain only the effective denoising transitions.
        scheduler.set_timesteps(steps + 1, device=self.device)
        sigmas = scheduler.sigmas[:-1]
        if sigmas[-1] != 0 or not (sigmas[:-1] > sigmas[1:]).all():
            raise ValueError("Expected strictly decreasing Z-Image-Turbo sigmas ending at zero.")
        return sigmas

    @torch.no_grad()
    def encode(self, prompt):
        embeddings, _ = self.pipe.encode_prompt(
            prompt=prompt,
            device=self.device,
            do_classifier_free_guidance=False,
            max_sequence_length=self.sampling.max_sequence_length,
        )
        return embeddings

    def initial_state(self, generator):
        return self.pipe.prepare_latents(
            1,
            self.transformer.in_channels,
            self.sampling.height,
            self.sampling.width,
            torch.float32,
            self.device,
            generator,
        )

    def predict(self, state, sigma, embeddings, learner=None):
        transformer = self.transformer if learner is None else learner
        # Z-Image conditions on (1 - sigma) and predicts the negative Euler velocity.
        inputs = list(state.to(self.dtype).unsqueeze(2).unbind(0))
        prediction = transformer(inputs, (1 - sigma).expand(state.shape[0]), embeddings, return_dict=False)[0]
        return -torch.stack(prediction).squeeze(2).float()

    @torch.no_grad()
    def decode(self, state, *, floating_pixels=False):
        vae = self.pipe.vae
        latents = state.to(vae.dtype) / vae.config.scaling_factor + vae.config.shift_factor
        decoded = vae.decode(latents, return_dict=False)[0]
        output_type = "pt" if floating_pixels else "pil"
        pixels = self.pipe.image_processor.postprocess(decoded.float() if floating_pixels else decoded, output_type=output_type)[0]
        return pixels.cpu() if floating_pixels else pixels

    def save_adapter(self, path):
        from peft import get_peft_model_state_dict

        self.pipe.save_lora_weights(
            path,
            transformer_lora_layers=get_peft_model_state_dict(self.transformer),
            transformer_lora_adapter_metadata=self.transformer.peft_config["default"].to_dict(),
        )
