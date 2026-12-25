"""Online T2I LoRA training on Qwen-Image-2512 with one prompt group per rank."""

import json
import os
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel

from lightx2v_rl.algorithms.fewstep.advantages import compute_weighted_advantages
from lightx2v_rl.algorithms.multistep.objectives import (
    art_loss,
    covariance_guidance,
    dpmpp_step,
    nft_loss,
    policy_loss,
    replay_steps,
    reverse_transition,
)
from lightx2v_rl.algorithms.multistep.qwen_image_2512_config import SAMPLERS
from lightx2v_rl.models.qwen_image_2512 import QwenImage2512
from lightx2v_rl.training.image_common import (
    prompt_indices,
    save_checkpoint,
    score_training_group,
    training_rows,
    validate_resume,
)
from lightx2v_rl.training.image_common import score_group as score_group


@dataclass
class ReplayState:
    index: int
    latent: torch.Tensor
    velocity: torch.Tensor | None = None
    observed: torch.Tensor | None = None
    old_log_prob: torch.Tensor | None = None
    old_mean: torch.Tensor | None = None


def randn_like(tensor, generator):
    return torch.randn(tensor.shape, device=tensor.device, dtype=tensor.dtype, generator=generator)


@torch.no_grad()
def rollout_group(model, condition, kind, options, generator, selection_generator):
    """Cache only replayed steps and keep terminal latents for reward training."""
    sigmas = model.sigmas
    steps = len(sigmas) - 1
    shared_steps = replay_steps(kind, steps, options.cps_window, selection_generator) if kind != "dance" else None
    dance_noise = model.initial_state(generator) if kind == "dance" else None
    endpoints, trajectories = [], []
    for _ in range(options.group_size):
        state = dance_noise if dance_noise is not None else model.initial_state(generator)
        selected = shared_steps
        if selected is None:
            selected = replay_steps(kind, steps, options.cps_window, selection_generator)
        records = []
        previous_clean = None
        for index, (sigma, next_sigma) in enumerate(zip(sigmas, sigmas[1:])):
            prediction = model.predict(state, sigma, condition)
            record = None
            if kind == "dpmpp":
                previous_sigma = sigmas[index - 1] if index > 0 else None
                updated, previous_clean = dpmpp_step(state, prediction, sigma, next_sigma, previous_sigma, previous_clean)
            elif kind == "ode" or (kind == "cps" and index not in selected):
                updated = state + (next_sigma - sigma) * prediction
                if kind == "ode":
                    record = ReplayState(index, state, velocity=prediction)
            elif kind == "dance" and next_sigma == 0 and index not in selected:
                updated = state - sigma * prediction
            else:
                transition = reverse_transition(state, prediction, sigma, next_sigma, kind, options.noise_level, sigmas[1])
                observed = transition.mean + transition.std * randn_like(state, generator)
                if index in selected:
                    record = ReplayState(
                        index,
                        state,
                        observed=observed,
                        old_log_prob=transition.log_prob(observed),
                        old_mean=transition.mean,
                    )
                # Dance scores the clean prediction at the last step, while
                # likelihood replay still uses the stochastic observation.
                updated = state - sigma * prediction if kind == "dance" and next_sigma == 0 else observed
            if record is not None:
                records.append(record)
            state = updated
        trajectories.append(records)
        endpoints.append(state)
    return endpoints, trajectories


@torch.no_grad()
def prepare_nft_states(model, condition, endpoints, generator):
    """Freeze old-policy predictions on freshly re-noised clean endpoints."""
    rows = []
    for endpoint in endpoints:
        row = []
        for index, sigma in enumerate(model.sigmas[:-1]):
            latent = (1 - sigma) * endpoint + sigma * randn_like(endpoint, generator)
            row.append(ReplayState(index, latent, velocity=model.predict(latent, sigma, condition)))
        rows.append(row)
    return rows


def group_advantages(rewards, kind):
    centered = rewards - rewards.mean()
    if kind != "dance":
        return centered / (rewards.std(unbiased=True) + 1e-4)
    # Preserve the scalar-only DanceGRPO path's global reward std.
    population = rewards
    if dist.is_initialized():
        parts = [torch.empty_like(rewards) for _ in range(dist.get_world_size())]
        dist.all_gather(parts, rewards)
        population = torch.cat(parts)
    return centered / (population.std(unbiased=False) + 1e-4)


def dance_multireward_advantages(scores, weights, normalization, device):
    # The scorer returns both the weighted total (for reporting) and the unweighted components.
    values = torch.tensor([[score[name] for name in weights] for score in scores], device=device, dtype=torch.float32)
    group_size = len(values)
    rank = 0
    use_max = normalization == "max_group_std"
    if use_max and dist.is_initialized():
        rank = dist.get_rank()
        shards = [torch.empty_like(values) for _ in range(dist.get_world_size())]
        dist.all_gather(shards, values)
        values = torch.cat(shards)
    groups = [index // group_size for index in range(len(values))]
    advantages = compute_weighted_advantages(
        dict(zip(weights, values.T, strict=True)),
        groups,
        weights,
        max_group_std=use_max,
    )
    return advantages[rank * group_size : (rank + 1) * group_size]


@contextmanager
def use_shadow(parameters, shadow):
    """Switch only LoRA parameters to the NFT rollout EMA."""
    with torch.no_grad():
        current = [parameter.detach().clone() for parameter in parameters]
        for parameter, old in zip(parameters, shadow):
            parameter.copy_(old)
    try:
        yield
    finally:
        with torch.no_grad():
            for parameter, saved in zip(parameters, current):
                parameter.copy_(saved)


def update_policy(
    model,
    config,
    condition,
    endpoints,
    trajectories,
    rewards,
    optimizer,
    parameters,
    selection_generator,
    *,
    advantages=None,
):
    options, method = config.training, config.algorithm
    kind = SAMPLERS[method]
    guidance = covariance_guidance(torch.stack(endpoints), rewards) if kind == "ode" else None
    if kind != "ode":
        if advantages is None:
            advantages = group_advantages(rewards, kind)
        advantages = advantages.clamp(-options.adv_clip, options.adv_clip)
    order = torch.randperm(len(trajectories), generator=selection_generator).tolist()
    update_count = 1 if method == "diffusionnft_on_policy" else 2
    window = len(order) // update_count
    losses, updates = [], 0
    for start in range(0, len(order), window):
        replay = [(row, state) for row in order[start : start + window] for state in trajectories[row]]
        optimizer.zero_grad(set_to_none=True)
        average = torch.zeros((), device=rewards.device)
        for microstep, (row, state) in enumerate(replay, 1):
            no_sync = getattr(model.transformer, "no_sync", nullcontext)
            sync = no_sync() if microstep < len(replay) else nullcontext()
            with sync:
                sigma, next_sigma = model.sigmas[state.index : state.index + 2]
                prediction = model.predict(state.latent, sigma, condition)
                if kind == "ode":
                    loss = art_loss(
                        prediction,
                        state.velocity,
                        guidance,
                        sigma,
                        next_sigma,
                        noise=config.sampling.noise_level,
                        threshold=options.kl_threshold,
                    )
                elif kind == "dpmpp":
                    loss = nft_loss(
                        prediction,
                        state.velocity,
                        endpoints[row],
                        state.latent,
                        sigma,
                        advantages[row],
                        beta=options.nft_beta,
                        adv_clip=options.adv_clip,
                    )
                else:
                    transition = reverse_transition(state.latent, prediction, sigma, next_sigma, kind, config.sampling.noise_level, model.sigmas[1])
                    loss = policy_loss(
                        transition,
                        state.observed,
                        state.old_log_prob,
                        state.old_mean,
                        advantages[row],
                        clip=options.ratio_clip,
                        kl_threshold=options.kl_threshold if method == "flow_dppo" else None,
                    )
                contribution = loss / len(replay)
                contribution.backward()
                average += contribution.detach()
        grad_norm = torch.nn.utils.clip_grad_norm_(parameters, options.grad_clip, error_if_nonfinite=True)
        # Avoid advancing AdamW momentum or weight decay with a zero gradient.
        if grad_norm > 0:
            optimizer.step()
            updates += 1
        losses.append(average)
    return torch.stack(losses), updates


def run_training(config, *, fewstep=None):
    if config.reward.get("unifiedreward_backend") == "responses" and config.reward.unifiedreward_weight:
        from lightx2v_rl.rewards.responses_api import preflight

        preflight()
    if not torch.cuda.is_available():
        raise RuntimeError("Qwen-Image-2512 training requires a CUDA GPU with BF16 support.")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    gpus_per_replica = config.training.gpus_per_replica
    if local_world_size * gpus_per_replica > torch.cuda.device_count():
        raise ValueError("LOCAL_WORLD_SIZE × training.gpus_per_replica exceeds the visible GPU count.")
    first = local_rank * gpus_per_replica
    devices = [torch.device("cuda", index) for index in range(first, first + gpus_per_replica)]
    for device in devices:
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError("Qwen-Image-2512 training requires native CUDA BF16 support.")
    torch.cuda.set_device(devices[0])
    if world_size > 1:
        # DDP has gradient buckets on every GPU in a model replica, so the
        # process group must allow collectives on all of those devices.
        dist.init_process_group("nccl")
    try:
        rank = dist.get_rank() if world_size > 1 else 0
        if config.algorithm == "longcat_geo":
            from lightx2v_rl.training.image_fewstep import train_prompt_groups
            from lightx2v_rl.training.tracking import image_swanlab

            def load_model(model_config, _device):
                return QwenImage2512(model_config, devices)

            with image_swanlab(config, rank) as monitor:
                train_prompt_groups(
                    config,
                    fewstep,
                    devices[0],
                    rank,
                    world_size,
                    monitor=monitor,
                    model_factory=load_model,
                )
        else:
            _run(config, devices, rank, world_size)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _run(config, devices, rank, world_size):
    from peft import set_peft_model_state_dict

    device = devices[0]
    options, kind = config.training, SAMPLERS[config.algorithm]
    reward_config = OmegaConf.to_container(config.reward, resolve=True)
    normalization = reward_config.pop("multireward_normalization", "group")
    component_weights = {
        name: reward_config[setting]
        for name, setting in (
            ("unifiedreward_normalized", "unifiedreward_weight"),
            ("hps_calibrated", "hps_weight"),
            ("pickscore_raw", "pickscore_weight"),
        )
        if reward_config.get(setting, 0) > 0
    }
    dance_multireward = kind == "dance" and len(component_weights) > 1
    dataset, rows = training_rows(config)
    output = Path(options.output_dir)
    if options.get("resume") is None and any(output.glob("rollout-*")):
        raise FileExistsError(f"Checkpoints already exist in {output}; set training.resume or choose a new output directory.")
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(options.seed)
    model = QwenImage2512(config, devices)
    parameters = [parameter for parameter in model.transformer.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=options.learning_rate, weight_decay=options.weight_decay)
    shadow = [parameter.detach().clone() for parameter in parameters] if config.algorithm == "diffusionnft_ema" else None
    start, updates = 0, 0
    if options.get("resume") is not None:
        state = torch.load(options.resume, map_location="cpu", weights_only=True)
        validate_resume(
            state,
            config,
            dataset,
            world_size,
            runtime_fields=() if dance_multireward else (("reward", "multireward_normalization"),),
        )
        set_peft_model_state_dict(model.transformer, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        if shadow is not None:
            for old, saved in zip(shadow, state["ema"], strict=True):
                old.copy_(saved)
        start, updates = state["rollout"], state["optimizer_updates"]
        del state

    # DDP broadcasts the trainable parameters and synchronizes only the last
    # replay backward of each update. Frozen BF16 weights load locally.
    transformer = model.transformer
    learner = transformer
    if world_size > 1:
        # All ranks load the same frozen weights and seed LoRA initialization.
        learner = DistributedDataParallel(
            transformer,
            device_ids=[device.index] if len(devices) == 1 else None,
            broadcast_buffers=False,
            init_sync=False,
        )
    indices = prompt_indices(rows, rank, world_size, options.seed, start, options.rollouts)
    for rollout_index, row_index in enumerate(indices, start + 1):
        seed = (options.seed + rollout_index * world_size + rank) % (2**63)
        noise_generator = torch.Generator(device=device).manual_seed(seed)
        selection_generator = torch.Generator().manual_seed(seed)
        prompt = dataset[row_index]["prompt"]
        condition = model.encode(prompt)
        with use_shadow(parameters, shadow) if shadow is not None else nullcontext():
            endpoints, trajectories = rollout_group(model, condition, kind, config.sampling, noise_generator, selection_generator)
            if kind == "dpmpp":
                trajectories = prepare_nft_states(model, condition, endpoints, noise_generator)
        scores = score_training_group(
            [model.decode(endpoint) for endpoint in endpoints],
            prompt,
            reward_config,
            return_components=dance_multireward,
        )
        advantages = None
        if dance_multireward:
            advantages = dance_multireward_advantages(scores, component_weights, normalization, device)
            scores = [score["score"] for score in scores]
        rewards = torch.tensor(scores, device=device, dtype=torch.float32)
        if not torch.isfinite(rewards).all():
            raise ValueError("Image reward must be finite in FP32.")
        model.transformer = learner
        losses, successful = update_policy(
            model,
            config,
            condition,
            endpoints,
            trajectories,
            rewards,
            optimizer,
            parameters,
            selection_generator,
            advantages=advantages,
        )
        model.transformer = transformer
        updates += successful
        if shadow is not None and successful:
            decay = min(max(updates - options.ema_delay, 0) * options.ema_rate, options.ema_max)
            with torch.no_grad():
                for old, parameter in zip(shadow, parameters):
                    old.lerp_(parameter, 1 - decay)
        logged = torch.stack((rewards.mean(), losses.mean()))
        if dist.is_initialized():
            dist.all_reduce(logged, op=dist.ReduceOp.AVG)
        if rank == 0:
            print(
                json.dumps(
                    {
                        "rollout": rollout_index,
                        "optimizer_updates": updates,
                        "reward": logged[0].item(),
                        "loss": logged[1].item(),
                    }
                ),
                flush=True,
            )
            if rollout_index % options.checkpoint_every == 0 or rollout_index == options.rollouts:
                checkpoint = save_checkpoint(model, optimizer, shadow, config, output, rollout_index, updates, dataset.fingerprint)
                print(f"Checkpoint saved to {checkpoint}", flush=True)
