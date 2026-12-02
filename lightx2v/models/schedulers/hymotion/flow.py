"""Fixed-grid Euler integration used by the pinned HY-Motion checkpoint."""

import itertools

import torch
from torch import Tensor


def odeint(function, initial, timesteps, method="euler"):
    if method != "euler":
        raise ValueError("The HY-Motion adapter supports the released Euler sampler")
    current = initial
    trajectory = [current]
    for start, end in itertools.pairwise(timesteps):
        current = current + (end - start) * function(start, current)
        trajectory.append(current)
    return torch.stack(trajectory)


def noise_from_seeds(latent: Tensor, seeds: int | list[int], seed_start: int = 0, random_generator_on_gpu: bool = True) -> Tensor:
    if isinstance(seeds, int):
        seeds = list(range(seeds))
    noise_list = []
    B = latent.shape[0]
    shape = (B, *latent.shape[1:])
    for seed in seeds:
        if random_generator_on_gpu:
            generator = torch.Generator(device=latent.device).manual_seed(seed + seed_start)
            noise_sample = torch.randn(shape, generator=generator, device=latent.device, dtype=latent.dtype)
        else:
            generator = torch.Generator().manual_seed(seed + seed_start)
            noise_sample = torch.randn(shape, generator=generator, device="cpu", dtype=latent.dtype).to(latent.device)
        noise_list.append(noise_sample)
    return torch.cat(noise_list, dim=0)
