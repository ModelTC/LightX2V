"""Qwen-Image-2512 Diffusers adapter for multi-step T2I LoRA training."""

from inspect import signature

import numpy as np
import torch
import torch.distributed as dist


class QwenImage2512:
    def __init__(self, config, devices):
        from diffusers import QwenImagePipeline
        from diffusers.pipelines.qwenimage.pipeline_qwenimage import calculate_shift
        from peft import LoraConfig

        device = self.device = devices[0]
        self.dtype = torch.bfloat16
        self.sampling = config.sampling
        self.pipe = QwenImagePipeline.from_pretrained(config.model_path, torch_dtype=self.dtype, local_files_only=True)
        for module in (self.pipe.transformer, self.pipe.vae, self.pipe.text_encoder):
            module.requires_grad_(False)
            module.eval()
        self.transformer = self.pipe.transformer
        self.uses_explicit_text_lengths = "txt_seq_lens" in signature(self.transformer.forward).parameters
        self.transformer.add_adapter(
            LoraConfig(
                r=config.training.lora_rank,
                lora_alpha=config.training.lora_alpha,
                target_modules=["to_q", "to_k", "to_v", "to_out.0"],
            )
        )
        # Keep optimizer state and LoRA updates in FP32. Autocast the forward
        # so the trainable adapters can operate on the frozen BF16 backbone.
        for parameter in self.transformer.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.float()
        self.transformer.enable_gradient_checkpointing()
        self.pipe.text_encoder.to(device)
        self.pipe.vae.to(device)
        self.place_transformer(devices, config.training.gpu_headroom_gib)
        edge = 2 * self.pipe.vae_scale_factor
        if self.sampling.height % edge or self.sampling.width % edge:
            raise ValueError(f"Image dimensions must be divisible by {edge} for the loaded VAE.")
        height, width = self.sampling.height // edge, self.sampling.width // edge
        self.img_shapes = [[(1, height, width)]]

        scheduler = self.pipe.scheduler
        self.schedule_shift = calculate_shift(
            height * width,
            scheduler.config.base_image_seq_len,
            scheduler.config.max_image_seq_len,
            scheduler.config.base_shift,
            scheduler.config.max_shift,
        )
        self.sigmas = self.schedule(self.sampling.steps)
        if self.transformer.config.guidance_embeds:
            raise ValueError("Expected the original Qwen-Image-2512 transformer without embedded guidance.")
        self.latent_mean = torch.tensor(self.pipe.vae.config.latents_mean, device=device, dtype=self.dtype)
        self.latent_std = torch.tensor(self.pipe.vae.config.latents_std, device=device, dtype=self.dtype)

    def schedule(self, steps):
        scheduler = self.pipe.scheduler
        scheduler.set_timesteps(sigmas=np.linspace(1.0, 1 / steps, steps), mu=self.schedule_shift, device=self.device)
        sigmas = tuple(scheduler.sigmas.cpu().tolist())
        if len(sigmas) != steps + 1 or sigmas[0] > 1 or sigmas[-1] != 0 or any(first <= second for first, second in zip(sigmas, sigmas[1:])):
            raise ValueError("Qwen scheduler must provide strictly decreasing sigmas in (0, 1] plus terminal zero.")
        if not 0 < sigmas[1] < 1:
            raise ValueError("The second Qwen sigma must lie in (0, 1).")
        return sigmas

    def place_transformer(self, devices, headroom_gib):
        from accelerate import dispatch_model, infer_auto_device_map

        # Keep the VAE and text encoder on the input/output GPU. Use the free
        # memory after placing them to partition whole transformer blocks.
        reserve = int(headroom_gib * 1024**3)
        budgets = [max(0, torch.cuda.mem_get_info(device)[0] - reserve) for device in devices]
        if dist.is_initialized():
            # Replicas must split the same blocks across corresponding devices
            # so the DDP reducer uses the same parameter/bucket layout.
            common = torch.tensor(budgets, dtype=torch.int64, device=self.device)
            dist.all_reduce(common, op=dist.ReduceOp.MIN)
            budgets = common.tolist()
        memory = {device.index: budget for device, budget in zip(devices, budgets, strict=True)}
        no_split = ["QwenImageTransformerBlock"]
        # Root layers and rotary embeddings are evaluated on the first GPU.
        # Keep the first allocation there, even if another GPU has more room.
        device_map = infer_auto_device_map(
            self.transformer,
            max_memory=memory,
            no_split_module_classes=no_split,
        )
        if any(device not in memory for device in device_map.values()):
            raise RuntimeError("Qwen-Image-2512 transformer does not fit on these GPUs. Increase training.gpus_per_replica or free GPU memory.")
        self.transformer = dispatch_model(self.transformer, device_map, main_device=self.device)

    @torch.no_grad()
    def encode(self, prompt):
        embeds, mask = self.pipe.encode_prompt(prompt=prompt, device=self.device, max_sequence_length=self.sampling.max_sequence_length)
        text_options = {}
        if self.uses_explicit_text_lengths:
            text_options["txt_seq_lens"] = mask.sum(dim=1).tolist() if mask is not None else [embeds.shape[1]]
        return embeds, mask, text_options

    def initial_state(self, generator):
        return self.pipe.prepare_latents(
            1,
            self.transformer.config.in_channels // 4,
            self.sampling.height,
            self.sampling.width,
            torch.float32,
            self.device,
            generator,
            None,
        )

    def predict(self, state, sigma, condition, learner=None):
        embeds, mask, text_options = condition
        timestep = torch.full((1,), sigma, device=self.device, dtype=self.dtype)
        transformer = self.transformer if learner is None else learner
        with torch.autocast(self.device.type, dtype=self.dtype):
            (velocity,) = transformer(
                hidden_states=state.to(self.dtype),
                timestep=timestep,
                guidance=None,
                encoder_hidden_states_mask=mask,
                encoder_hidden_states=embeds,
                img_shapes=self.img_shapes,
                return_dict=False,
                **text_options,
            )
        return velocity.float()

    @torch.no_grad()
    def decode(self, endpoint, *, floating_pixels=False):
        latents = self.pipe._unpack_latents(endpoint, self.sampling.height, self.sampling.width, self.pipe.vae_scale_factor).to(self.dtype)
        latents = latents * self.latent_std.view(1, -1, 1, 1, 1) + self.latent_mean.view(1, -1, 1, 1, 1)
        frames = self.pipe.vae.decode(latents, return_dict=False)[0][:, :, 0]
        output_type = "pt" if floating_pixels else "pil"
        image = self.pipe.image_processor.postprocess(frames.float() if floating_pixels else frames, output_type=output_type)[0]
        return image.cpu() if floating_pixels else image

    def save_adapter(self, path):
        from peft import get_peft_model_state_dict

        self.pipe.save_lora_weights(
            path,
            transformer_lora_layers=get_peft_model_state_dict(self.transformer),
            transformer_lora_adapter_metadata=self.transformer.peft_config["default"].to_dict(),
        )
