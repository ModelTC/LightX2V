"""DiffusionART timestep selection, replay batching and batched image velocity loss."""

import hashlib
import random

import torch


def art_training_positions(training, steps, rollout, *, high_noise_pool_size=4):
    if training.get("timestep_selection", "configured") == "configured":
        return tuple(range(steps))
    # Match upstream's private RNG, keyed by global seed and one-based
    # rollout attempt so every rank and resumed run draws the same pair.
    digest = hashlib.sha256(f"diffusionart/high_noise/v1:{training.seed}:{rollout}".encode()).digest()
    generator = random.Random(int.from_bytes(digest, "big"))
    return tuple(sorted(generator.sample(range(high_noise_pool_size), 2)))


def update_windows(prompts, samples, steps, generator):
    """Split every prompt evenly, then shuffle replay rows inside each window."""
    half = samples // 2
    orders = torch.stack([torch.randperm(samples, generator=generator) for _ in range(prompts)])
    offsets = torch.arange(prompts)[:, None] * samples
    for members in (orders[:, :half], orders[:, half:]):
        rows = (members + offsets).flatten()
        rows = rows[torch.randperm(len(rows), generator=generator)]
        yield rows.repeat_interleave(steps), torch.arange(steps).repeat(len(rows))


@torch.no_grad()
def reward_direction(endpoints, rewards, gain):
    """Unbiased covariance, historical MAD/RMS direction and exact tie handling."""
    centered = rewards - rewards.mean()
    centered = torch.where(rewards.max() == rewards.min(), 0.0, centered)
    centered = centered.reshape(-1, 1, 1, 1)
    covariance = (centered * endpoints).sum(0) / (len(rewards) - 1)
    direction = covariance / torch.where(centered.abs().mean() > 0, centered.abs().mean(), 1.0)
    direction = direction / direction.square().mean().sqrt().clamp_min(1e-5)
    return gain * direction / direction.square().mean().sqrt().clamp_min(1e-5)


def velocity_loss(current, old, direction, t, next_t, noise, kl_limit):
    """Frozen velocity target, linear-sigma weighting and directional KL mask."""
    drift = current.float() - old.detach().float()
    residual = drift + direction.detach()
    dims = (1, 2, 3)
    dt = t - next_t
    first = torch.isclose(t, torch.ones_like(t), atol=1e-5, rtol=0)
    variance = torch.where(first, noise**2, noise**2 * t / (1 - t).clamp_min(1e-5) * dt)
    coefficient = torch.where(first, dt, dt * (1 + noise**2 / 2))
    kl = drift.detach().square().mean(dims) * coefficient.square() / (2 * variance.clamp_min(1e-10))
    outward = (drift.detach() * -residual.detach()).mean(dims) > 0
    active = direction.detach().square().mean(dims) > 0
    keep = active & ((kl < kl_limit) | ~outward)
    return (t * torch.where(keep, residual.square().mean(dims), 0.0)).sum()
