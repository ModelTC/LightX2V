"""Multi-step image objectives (DiffusionART arXiv:2610.12572, §4 and §5.1).

Qwen predicts noise minus clean image, the negative of the paper's reverse
velocity. Rollout/replay retain packed latents and do their arithmetic in FP32.
"""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Transition:
    mean: torch.Tensor
    std: float | torch.Tensor
    gaussian: bool

    def log_prob(self, sample, event_dims=None):
        residual = (sample.detach() - self.mean).square().mean(dim=event_dims, keepdim=event_dims is not None)
        if self.gaussian:
            scale = self.std * math.sqrt(2 * math.pi)
            log_scale = scale.log() if isinstance(scale, torch.Tensor) else math.log(scale)
            residual = -residual / (2 * self.std**2) - log_scale
        else:
            # Flow-GRPO-Fast uses the CPS negative MSE surrogate.
            residual = -residual
        return residual if event_dims is None else residual.reshape(-1)


def reverse_transition(state, velocity, sigma, next_sigma, kind, noise, second_sigma):
    """Compute the same stochastic kernel at rollout and policy replay."""
    dt = next_sigma - sigma
    batched = isinstance(sigma, torch.Tensor)
    sqrt = torch.sqrt if batched else math.sqrt
    if kind == "cps":
        std = next_sigma * math.sin(noise * math.pi / 2)
        clean = state - sigma * velocity
        terminal = state + (1 - sigma) * velocity
        remaining = next_sigma**2 - std**2
        remaining = remaining.clamp_min(0) if batched else max(0, remaining)
        mean = (1 - next_sigma) * clean + sqrt(remaining) * terminal
        return Transition(mean, std, gaussian=False)
    if kind == "dance":
        # Score of the forward Gaussian with clean endpoint x - sigma * v.
        score = -(state - (1 - sigma) * (state - sigma * velocity)) / sigma**2
        mean = state + dt * (velocity - 0.5 * noise**2 * score)
        return Transition(mean, noise * sqrt(-dt), gaussian=True)
    if kind == "sde":
        denominator = 1 - (torch.where(sigma == 1, second_sigma, sigma) if batched else (second_sigma if sigma == 1 else sigma))
        diffusion_sq = noise**2 * sigma / denominator
        mean = state * (1 + diffusion_sq * dt / (2 * sigma))
        mean = mean + velocity * dt * (1 + diffusion_sq * (1 - sigma) / (2 * sigma))
        return Transition(mean, sqrt(-dt * diffusion_sq), gaussian=True)
    raise ValueError(f"Unknown stochastic sampler {kind!r}")


def replay_steps(kind, steps, count, generator):
    """CPS uses a shared contiguous window. Dance subselects per trajectory."""
    if kind == "cps":
        # The terminal CPS transition has zero variance.
        start = int(torch.randint(steps - count, (), generator=generator))
        return tuple(range(start, start + count))
    if kind == "dance":
        return tuple(sorted(torch.randperm(steps, generator=generator)[: steps - 1].tolist()))
    return tuple(range(steps - 1 if kind == "sde" else steps))


def policy_loss(transition, observed, old_log_prob, old_mean, advantage, *, clip, kl_threshold=None, event_dims=None):
    log_ratio = transition.log_prob(observed, event_dims) - old_log_prob.detach()
    if kl_threshold is not None:
        kl = (transition.mean.detach() - old_mean.detach()).square().mean(dim=event_dims, keepdim=event_dims is not None) / (2 * transition.std**2)
        if event_dims is not None:
            kl = kl.reshape(-1)
        outward = log_ratio.detach() * advantage > 0
        keep = (kl < kl_threshold) | ~outward
        return -advantage * log_ratio.masked_fill(~keep, -torch.inf).exp()
    ratio = log_ratio.exp()
    return torch.maximum(-advantage * ratio, -advantage * ratio.clamp(1 - clip, 1 + clip))


def covariance_guidance(endpoints, rewards):
    centered = rewards - rewards.mean()
    weights = centered.reshape(-1, *([1] * (endpoints.ndim - 1)))
    covariance = (weights * (endpoints - endpoints.mean(dim=0))).mean(dim=0)
    rms = covariance.square().mean().sqrt()
    return covariance / torch.where(rms > 0, rms, 1.0)


def art_loss(prediction, old_prediction, guidance, sigma, next_sigma, *, noise, threshold):
    drift = prediction - old_prediction.detach()
    # Qwen's velocity points toward noise. Reward tilting shifts it toward -G.
    residual = drift + guidance.detach()
    step_size = sigma - next_sigma
    if sigma == 1:
        coefficient = step_size
        variance = noise**2
    else:
        coefficient = step_size * (1 + noise**2 / 2)
        variance = noise**2 * sigma / (1 - sigma) * step_size
    kl = drift.detach().square().mean() * coefficient**2 / (2 * variance)
    outward = (drift.detach() * -residual.detach()).sum() > 0
    keep = (kl < threshold) | ~outward
    return sigma * torch.where(keep, residual.square().mean(), 0.0)


def nft_loss(prediction, old_prediction, endpoint, state, sigma, advantage, *, beta, adv_clip):
    probability = (1 + (advantage / adv_clip).clamp(-1, 1)) / 2
    old = old_prediction.detach()
    correction = beta * (prediction - old)
    residual = state - sigma * old - endpoint
    positive = residual - sigma * correction
    negative = residual + sigma * correction
    positive_loss = positive.square().mean() / positive.detach().abs().mean().clamp_min(1e-5)
    negative_loss = negative.square().mean() / negative.detach().abs().mean().clamp_min(1e-5)
    return (probability * positive_loss + (1 - probability) * negative_loss) * (adv_clip / beta)


def dpmpp_step(state, velocity, sigma, next_sigma, previous_sigma, previous_clean):
    """Deterministic midpoint DPM-Solver++ for NFT's endpoint rollout."""
    clean = state - sigma * velocity
    if previous_clean is None or next_sigma == 0:
        return state + (next_sigma - sigma) * velocity, clean
    if previous_sigma == 1:
        # The previous log SNR is -inf, so the midpoint correction vanishes.
        return state + (next_sigma - sigma) * velocity, clean

    def log_snr(t):
        return math.log1p(-t) - math.log(t)

    interval = log_snr(next_sigma) - log_snr(sigma)
    previous_interval = log_snr(sigma) - log_snr(previous_sigma)
    coefficient = (1 - next_sigma) * math.expm1(-interval)
    corrected = clean + (0.5 * interval / previous_interval) * (clean - previous_clean)
    return (next_sigma / sigma) * state - coefficient * corrected, clean
