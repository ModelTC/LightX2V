import torch

from lightx2v.models.schedulers.scheduler import BaseScheduler


def shift_timesteps(raw_t, shift):
    return shift * raw_t / (1 + (shift - 1) * raw_t)


class KandinskyS2VEulerScheduler(BaseScheduler):
    """Flow matching for the base checkpoints. LightX2V counts Euler updates, not grid points."""

    def __init__(self, config):
        super().__init__(config)
        self.keep_latents_dtype_in_scheduler = True
        self.num_train_timesteps = config["num_train_timesteps"]
        # Match Diffusers: construct and shift the grid on CPU, then append the terminal zero.
        grid = torch.linspace(1.0, 0.0, self.infer_steps + 1, dtype=torch.float32, device="cpu")
        self.grid = shift_timesteps(grid, float(config["sample_shift"]))

    def prepare(self, noise):
        self.latents = noise
        self.sigmas = self.grid.to(noise.device)
        self.timesteps = self.sigmas[:-1] * self.num_train_timesteps

    def step_pre(self, step_index):
        super().step_pre(step_index)
        self.timestep_input = self.timesteps[step_index].expand(1)

    def step_post(self):
        delta = self.sigmas[self.step_index + 1] - self.sigmas[self.step_index]
        self.latents = self.latents + delta * self.noise_pred.float()

    def clear(self):
        self.latents = None
        self.noise_pred = None


class KandinskyS2VScheduler(BaseScheduler):
    """pi-Flow sampler of the distilled checkpoints.

    Each step evaluates the DiT once. Its widened output holds ``n_grid`` x0 predictions over the current segment,
    and a network-free policy interpolates them while integrating the flow down to the next grid point in FP32.
    Latents are ``[frames, height, width, channels]`` and stay in FP32 between steps.
    """

    def __init__(self, config):
        super().__init__(config)
        self.keep_latents_dtype_in_scheduler = True
        self.shift = float(config["sample_shift"])
        self.n_grid = config["n_grid"]
        self.eps = config["piflow_eps"]
        self.num_policy_substeps = config["num_policy_substeps"]
        self.num_train_timesteps = config["num_train_timesteps"]
        final_scale = config["final_step_size_scale"]
        segment = 1.0 / (self.infer_steps - (1.0 - final_scale))
        self.segments = [segment] * (self.infer_steps - 1) + [segment * final_scale]

    def prepare(self, noise):
        self.latents = noise
        # Walked one segment at a time, as the native sampler does; `1 - i * segment` differs in the last bits.
        raw_t = torch.ones((), dtype=torch.float32, device=noise.device)
        raw_timesteps = []
        for segment in self.segments:
            raw_timesteps.append(raw_t)
            raw_t = (raw_t - segment).clamp(min=self.eps)
        self.raw_timesteps = torch.stack(raw_timesteps)
        self.sigmas = shift_timesteps(self.raw_timesteps, self.shift)
        self.timesteps = self.sigmas * self.num_train_timesteps

    def step_pre(self, step_index):
        super().step_pre(step_index)
        self.timestep_input = self.timesteps[step_index].expand(1)

    def step_post(self):
        sample = self.latents
        sigma = self.sigmas[self.step_index]
        raw_src = self.raw_timesteps[self.step_index]
        # The policy sees the nominal segment, so the final one ends at 0; only the rollout stops at eps.
        segment = self.segments[self.step_index]
        raw_dst = (raw_src - segment).clamp(min=self.eps)

        # The frame axis plays the batch axis of the reference sampler: [frames, n_grid, height, width, channels].
        prediction = self.noise_pred.float()
        prediction = prediction.reshape(*prediction.shape[:-1], self.n_grid, sample.shape[-1]).movedim(-2, 1)
        x0_grid = sample.unsqueeze(1) - sigma * prediction
        policy_dst = (self._unwarp(sigma) - segment).clamp(min=0)
        policy_size = (self._unwarp(sigma) - policy_dst).clamp(min=self.eps)

        delta = raw_src - raw_dst
        num_substeps = int((delta * self.num_policy_substeps).round().clamp(min=1).item())
        substep = delta / num_substeps
        raw_t, x_t = raw_src, sample
        for _ in range(num_substeps):
            x0 = self._interpolate(x0_grid, (self._unwarp(sigma) - policy_dst) / policy_size)
            velocity = (x_t - x0) / sigma.clamp(min=self.eps)
            raw_t = (raw_t - substep).clamp(min=0)
            sigma_next = shift_timesteps(raw_t, self.shift)
            x_t = x_t + velocity * (sigma_next - sigma)
            sigma = sigma_next
        self.latents = x_t

    def _unwarp(self, sigma):
        return sigma / (self.shift + (1 - self.shift) * sigma)

    @staticmethod
    def _interpolate(grid, t):
        t = t.clamp(min=0, max=1) * (grid.shape[1] - 1)
        t0 = t.floor().to(torch.long).clamp(min=0, max=grid.shape[1] - 2)
        t1 = t0 + 1
        return (t1 - t) * grid[:, t0] + (t - t0) * grid[:, t1]

    def clear(self):
        self.latents = None
        self.noise_pred = None
