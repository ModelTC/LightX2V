import math

import torch

from lightx2v.models.schedulers.scheduler import BaseScheduler
from lightx2v_platform.base.global_var import AI_DEVICE


class IdeogramScheduler(BaseScheduler):
    """Euler integration from noise to data on the resolution-dependent logit-normal grid."""

    def prepare(self, seed, height, width):
        mu = self.config["mu"] + self.config["alpha"] * math.log(height * width / 512**2)
        intervals = torch.linspace(0, 1, self.infer_steps + 1, dtype=torch.float32).to(AI_DEVICE)
        times = 1 - torch.sigmoid(mu + self.config["std"] * torch.special.ndtri(intervals.double()))
        self.timesteps = times.clamp(1 / (1 + math.exp(9)), 1 / (1 + math.exp(-7.5))).float().flip(0)
        generator = torch.Generator(device=AI_DEVICE).manual_seed(seed)
        self.latents = torch.randn((height // 16 * (width // 16), self.config["in_channels"]), dtype=torch.float32, device=AI_DEVICE, generator=generator)

    def step_pre(self, step_index):
        self.step_index = step_index

    def step_post(self):
        i = self.step_index
        self.latents = self.latents + self.noise_pred * (self.timesteps[i + 1] - self.timesteps[i])

    def clear(self):
        self.latents = self.noise_pred = self.timesteps = None
        self.step_index = 0
