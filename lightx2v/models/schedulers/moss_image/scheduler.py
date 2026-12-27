import torch
from diffusers import FlowMatchEulerDiscreteScheduler

from lightx2v.models.schedulers.scheduler import BaseScheduler
from lightx2v.utils.envs import DTYPE_MAP
from lightx2v_platform.base.global_var import AI_DEVICE


def moss_sigmas(steps, total, shift, training_shift):
    """Snap the shifted inference grid to the nearest training noise levels."""
    if steps < 1 or shift <= 0 or training_shift <= 0:
        raise ValueError("MOSS steps and shifts must be positive")

    def grid(count, scale):
        values = torch.linspace(1, scale / (total + scale - 1), count, dtype=torch.float32)
        return scale * values / (1 + (scale - 1) * values)

    sigmas = grid(steps, shift)
    training = grid(total, training_shift).flip(0)
    right = torch.searchsorted(training, sigmas).clamp_max(total - 1)
    left = (right - 1).clamp_min(0)
    nearest = torch.where((sigmas - training[left]).abs() <= (training[right] - sigmas).abs(), left, right)
    return torch.unique_consecutive(training[nearest]).tolist()


class MossImageScheduler(BaseScheduler):
    def __init__(self, config):
        super().__init__(config)
        self.keep_latents_dtype_in_scheduler = True
        self.latent_dtype = DTYPE_MAP[config.get("latent_dtype", "fp32")]
        total = config["num_train_timesteps"]
        self.sigmas = moss_sigmas(self.infer_steps, total, config["sample_shift"], config["training_shift"])
        self.solver = FlowMatchEulerDiscreteScheduler(num_train_timesteps=total, shift=1.0)

    def prepare(self, input_info):
        generator = torch.Generator(device="cpu").manual_seed(input_info.seed)
        self.latents = torch.randn(input_info.latent_shape, generator=generator, dtype=torch.float32).to(AI_DEVICE)
        self.solver.set_timesteps(sigmas=self.sigmas, device=AI_DEVICE)
        self.infer_steps = len(self.solver.timesteps)

    def step_pre(self, step_index):
        super().step_pre(step_index)
        # DiffSynth rounds the Euler input to BF16 before each step.
        self.latents = self.latents.to(self.latent_dtype)
        self.timestep = self.solver.timesteps[step_index]

    def step_post(self):
        self.latents = self.solver.step(self.noise_pred, self.timestep, self.latents, return_dict=False)[0]

    def clear(self):
        self.infer_steps = len(self.sigmas)
        self.step_index = 0
        self.latents = self.timestep = self.noise_pred = None
