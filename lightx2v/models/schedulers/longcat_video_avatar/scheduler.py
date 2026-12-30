import torch

from lightx2v.models.schedulers.scheduler import BaseScheduler


def lora_strengths_by_step(config):
    """Return the (DMD, OPSD) strengths for each denoising step."""
    alpha = config["mix_alpha"]
    mix_steps = config["mix_steps"]
    return [(alpha, 1.0 - alpha)] * mix_steps + [(0.0, 1.0)] * (config["infer_steps"] - mix_steps)


class LongCatVideoAvatarScheduler(BaseScheduler):
    def __init__(self, config):
        super().__init__(config)
        self.keep_latents_dtype_in_scheduler = True
        self.lora_schedule = lora_strengths_by_step(config)
        train_steps = 1000
        stride = train_steps // self.infer_steps
        raw_sigmas = torch.linspace(1, 0, train_steps, dtype=torch.float32)[::stride]
        shift = config["sample_shift"]
        sigmas = shift * raw_sigmas / (1 + (shift - 1) * raw_sigmas)
        # Keep sigmas on CPU for step selection. The Euler step only needs the differences on device.
        self.sigmas = torch.cat((sigmas, sigmas.new_zeros(1)))
        self.sigma_deltas = self.sigmas[:-1] - self.sigmas[1:]
        self.timesteps = sigmas * train_steps
        self.noise_pred = None

    def prepare(self, info, reference, generator, anchor=None):
        device = generator.device
        latent_frames = (info.num_frames - 1) // self.config["vae_scale"] + 1
        if reference is None:
            height, width = (side // self.config["vae_scale_factor"] for side in info.size)
            self.num_cond_latents = 0
        else:
            self.num_cond_latents, height, width = reference.shape[-3:]
        shape = (1, self.config["in_channels"], latent_frames, height, width)
        # The release samples continuation noise directly in BF16, then prepends the FP32 anchor.
        dtype = torch.bfloat16 if anchor is not None else torch.float32
        self.latents = torch.randn(shape, generator=generator, device=device, dtype=dtype)
        if reference is not None:
            self.latents[:, :, : self.num_cond_latents] = reference
        if anchor is not None:
            self.latents = torch.cat((anchor, self.latents), dim=2)
            self.num_cond_latents += 1
        self.sigma_deltas = self.sigma_deltas.to(device)
        self.timesteps = self.timesteps.to(device)

    def step_pre(self, step_index):
        super().step_pre(step_index)
        self.lora_strengths = self.lora_schedule[step_index]

    def step_post(self):
        # The upstream pipeline negates the DiT prediction before its Euler step.
        self.latents[:, :, self.num_cond_latents :] += self.sigma_deltas[self.step_index] * self.noise_pred
        self.noise_pred = None

    def clear(self):
        self.latents = None
        self.noise_pred = None
