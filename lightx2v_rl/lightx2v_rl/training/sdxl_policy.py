"""Stochastic SDXL rollouts and replay in linear Flow Matching coordinates."""

from typing import NamedTuple

import torch
import torch.distributed as dist

from lightx2v_rl.algorithms.fewstep.bridge import geo_reweight_scale, geo_transition_parameters
from lightx2v_rl.algorithms.multistep.objectives import Transition, replay_steps, reverse_transition
from lightx2v_rl.algorithms.multistep.sdxl_config import LONGCAT_SAMPLERS

EVENT_DIMS = (1, 2, 3)


class PolicyReplay(NamedTuple):
    states: torch.Tensor
    observed: torch.Tensor
    log_probs: torch.Tensor
    means: torch.Tensor
    positions: torch.Tensor


def policy_transition(state, velocity, sigma, next_sigma, kind, noise_level, second_sigma, noise_cap=None):
    """Map Euler's z = x0 + sigma*eps to x_t = z/(1+sigma)."""
    sigma = sigma.reshape(-1, 1, 1, 1)
    next_sigma = next_sigma.reshape(-1, 1, 1, 1)
    linear_state = state / (1 + sigma)
    t, next_t = sigma / (1 + sigma), next_sigma / (1 + next_sigma)
    if kind == "longcat_geo":
        mean, std = geo_transition_parameters(velocity, linear_state, t, next_t)
        return Transition(mean, std, gaussian=True)
    if kind == "longcat":
        dt = t - next_t
        std = (noise_level * (dt * t / (1 - t)).sqrt()).clamp_max(noise_cap)
        diffusion_sq = std.square() / dt
        drift = velocity + diffusion_sq / (2 * t) * (linear_state + (1 - t) * velocity)
        return Transition(linear_state - dt * drift, std, gaussian=True)
    return reverse_transition(linear_state, velocity, t, next_t, kind, noise_level, second_sigma)


def longcat_loss(policy, transition, reference, t, next_t, kl_beta, *, geo_multiplier=None):
    if geo_multiplier is None:
        # Technical report equations (7) and (8), in linear noise coordinates.
        kl_scale = t / ((t - next_t) * (1 - t))
        policy_scale = kl_scale.sqrt()
    else:
        policy_scale = geo_reweight_scale(t, next_t) * geo_multiplier
        kl_scale = policy_scale.square()
    result = policy_scale * policy
    if reference is not None:
        kl = (transition.mean - reference.mean).square().mean(dim=EVENT_DIMS)
        kl = kl / (2 * transition.std.flatten().square())
        result = result + kl_beta * kl_scale * kl
    return result


@torch.no_grad()
def rollout_policy_batch(model, condition, schedule, state, kind, noise_level, positions, generator, *, noise_cap=None):
    times, sigmas, linear_sigma, _ = schedule
    stored = []
    single_branch = kind in LONGCAT_SAMPLERS
    start_step = positions[0] if single_branch else 0
    for step in range(start_step, len(times)):
        time = times[step]
        sigma, next_sigma = sigmas[step : step + 2]
        batch_sigma = sigma.expand(len(state))
        epsilon = model.epsilon(state, time.expand(len(state)), batch_sigma, condition)
        euler = state + (next_sigma - sigma) * epsilon
        if (kind == "cps" or single_branch) and step not in positions:
            state = euler
            continue
        transition = policy_transition(
            state,
            model.velocity(state, batch_sigma, epsilon),
            batch_sigma,
            next_sigma.expand(len(state)),
            kind,
            noise_level,
            linear_sigma[1],
            noise_cap,
        )
        noise = torch.randn(state.shape, device=state.device, generator=generator, dtype=state.dtype)
        observed = transition.mean + transition.std * noise
        if kind == "dance" or step in positions:
            stored.append((state, observed, transition.log_prob(observed, EVENT_DIMS), transition.mean))
        state = euler if kind == "dance" and step == len(times) - 1 else observed * (1 + next_sigma)
    columns = [torch.stack(column, dim=1) for column in zip(*stored, strict=True)]
    if kind == "dance":
        rows = torch.arange(len(state), device=state.device)[:, None]
        columns = [column[rows, positions] for column in columns]
    else:
        positions = torch.tensor(positions, device=state.device).expand(len(state), -1)
    return state, PolicyReplay(*columns, positions)


def policy_positions(kind, steps, window, size, shuffle, device, *, sde_range=None):
    if kind in LONGCAT_SAMPLERS:
        lo, hi = sde_range
        return (int(torch.randint(lo, hi + 1, (), generator=shuffle)),)
    if kind != "dance":
        return replay_steps(kind, steps, window, shuffle)
    return torch.tensor([replay_steps(kind, steps, window, shuffle) for _ in range(size)], device=device)


def scalar_advantages(rewards, kind):
    centered = rewards - rewards.mean(dim=1, keepdim=True)
    if kind != "dance":
        return centered / (rewards.std(dim=1, keepdim=True) + 1e-4)
    population = rewards
    if dist.is_initialized():
        shards = [torch.empty_like(rewards) for _ in range(dist.get_world_size())]
        dist.all_gather(shards, rewards.contiguous())
        population = torch.cat(shards)
    return centered / (population.std(correction=0) + 1e-4)
