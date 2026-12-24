"""Fixed-grid Euler integration used by the pinned HY-Motion checkpoint."""

import itertools

import torch
from torch import Tensor


def euler_sample(function, initial, timesteps, method="euler"):
    if method != "euler":
        raise ValueError("The HY-Motion adapter supports the released Euler sampler")
    current = initial
    for start, end in itertools.pairwise(timesteps):
        current = current + (end - start) * function(start, current)
    return current


def noise_from_seeds(latent: Tensor, seeds: list[int], random_generator_on_gpu: bool = True) -> Tensor:
    device = latent.device if random_generator_on_gpu else torch.device("cpu")
    noise = []
    for seed in seeds:
        generator = torch.Generator(device=device).manual_seed(seed)
        noise.append(torch.randn(latent.shape, generator=generator, device=device, dtype=latent.dtype))
    return torch.cat(noise, dim=0).to(latent.device)
