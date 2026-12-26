"""Diffusers Euler schedule and FP32 classifier-free guidance for SDXL."""

import torch
from diffusers.schedulers.scheduling_euler_discrete import EulerDiscreteScheduler
from diffusers.utils.torch_utils import randn_tensor


def prepare_schedule(config, request, steps, device):
    scheduler = EulerDiscreteScheduler.from_config(config)
    custom = request.timesteps is not None or request.sigmas is not None
    scheduler.set_timesteps(None if custom else steps, device=device, timesteps=request.timesteps, sigmas=request.sigmas)
    scheduler.set_begin_index(0)
    timesteps = scheduler.timesteps
    if request.denoising_end is not None and 0 < request.denoising_end < 1:
        n = scheduler.config.num_train_timesteps
        cutoff = round(n - request.denoising_end * n)
        timesteps = timesteps[timesteps >= cutoff]
    return scheduler, timesteps


def prepare_latents(request, shape, device, sigma):
    generator = request.generator
    if generator is None and request.seed is not None:
        generator = torch.Generator(device=device).manual_seed(request.seed)
    if isinstance(generator, list) and len(generator) != shape[0]:
        raise ValueError("Provide one generator per output image")
    if request.latents is None:
        latents = randn_tensor(shape, device=device, dtype=torch.float32, generator=generator)
    else:
        if tuple(request.latents.shape) != shape:
            raise ValueError(f"Expected latents of shape {shape}")
        latents = request.latents.to(device=device, dtype=torch.float32)
    return latents * sigma


def apply_guidance(noise, scale, rescale):
    negative, positive = noise.chunk(2)
    guided = negative + scale * (positive - negative)
    if rescale > 0:
        dims = (1, 2, 3)
        ratio = positive.std(dim=dims, keepdim=True) / guided.std(dim=dims, keepdim=True)
        guided = rescale * (guided * ratio) + (1 - rescale) * guided
    return guided
