import torch

from lightx2v_train.model_capabilities import BoundCapability, OPSDCapability


class ZImageOPSDCapability(BoundCapability, OPSDCapability):
    @torch.no_grad()
    def encode_conditions(self, batch):
        model = self.model
        images = batch["inputs"]["target_pixel_values"].to(device=model.device, dtype=model.text_encoder_dtype)
        return model.condition_encoder.encode(batch["conditioning"]["prompt"], images)

    @torch.no_grad()
    def prepare_latents(self, batch):
        batch_size, _, height, width = batch["inputs"]["target_pixel_values"].shape
        return self.model.prepare_infer_latents(height, width, batch_size=batch_size)

    def build_schedule(self, latents, num_steps):
        if num_steps != 4:
            raise ValueError("Z-Image-Turbo D-OPSD requires four denoising steps.")
        # Match the reference rounding order: cast each tick to BF16 before division.
        ticks = latents.new_tensor([0, 100.0000014901161, 250, 500, 1000])
        times = (ticks / 1000)[:, None].expand(-1, latents.shape[0])
        return tuple(zip(times[:-1], times[1:], strict=True))

    def predict_velocity(self, latents, t, condition, role):
        model = self.model
        inputs = list(latents.unsqueeze(2).unbind(0))
        with model.use_adapter(role):
            outputs = model.transformer(inputs, t, condition, return_dict=False)[0]
        # Clean time increases from 0 to 1. The DiT already returns velocity in this direction.
        return torch.stack(outputs, dim=0).squeeze(2)

    def step(self, latents, velocity, t, next_t):
        return latents + velocity * (next_t - t).view(-1, 1, 1, 1)

    def adapter_pairs(self):
        return self.model.adapter_pairs()
