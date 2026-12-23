"""Online SDXL reinforcement learning with complete prompt groups and two DDP updates."""

import asyncio
import json
import os
from contextlib import nullcontext
from itertools import islice
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel

from lightx2v_rl.algorithms.diffusionart import art_training_positions, reward_direction, update_windows, velocity_loss
from lightx2v_rl.algorithms.multistep.objectives import policy_loss
from lightx2v_rl.algorithms.multistep.sdxl_config import LONGCAT_SAMPLERS, SDXL_POLICY_SAMPLERS, validate_sdxl
from lightx2v_rl.data.opengpt4o import OpenGPT4oDataset
from lightx2v_rl.models.sdxl import SDXL
from lightx2v_rl.training.eval_previews import eval_previews, preview_indices, save_eval_previews
from lightx2v_rl.training.image_common import (
    prompt_indices,
    save_checkpoint,
    score_group,
    training_rows,
    validate_resume,
)
from lightx2v_rl.training.image_multireward import score_multireward_groups
from lightx2v_rl.training.sdxl_policy import (
    EVENT_DIMS,
    PolicyReplay,
    longcat_loss,
    policy_positions,
    policy_transition,
    rollout_policy_batch,
    scalar_advantages,
)
from lightx2v_rl.training.tracking import image_swanlab


def latent_shape(model):
    return (
        model.transformer.config.in_channels,
        model.sampling.height // model.pipe.vae_scale_factor,
        model.sampling.width // model.pipe.vae_scale_factor,
    )


def denoise(model, condition, schedule, z, capture_positions=()):
    steps, sigma, _, _ = schedule
    states, predictions = [], []
    for slot, time in enumerate(steps):
        current_sigma = sigma[slot].expand(len(z))
        epsilon = model.epsilon(z, time.expand(len(z)), current_sigma, condition)
        if slot in capture_positions:
            states.append(z)
            predictions.append(model.velocity(z, current_sigma, epsilon))
        z = z + (sigma[slot + 1] - sigma[slot]) * epsilon
    replay = (torch.stack(states, dim=1), torch.stack(predictions, dim=1)) if capture_positions else None
    return z, replay


@torch.no_grad()
def generate(model, condition, schedule, size, generator, *, capture_positions=(), floating_pixels=False):
    # Draw the complete group before splitting so rollout microbatching does not change the noise.
    initial_latents = schedule[3] * torch.randn((size, *latent_shape(model)), device=model.device, generator=generator)
    endpoints, states, predictions = [], [], []
    for z in initial_latents.split(model.sampling.microbatch):
        z, replay = denoise(model, condition.select([0] * len(z)), schedule, z, capture_positions)
        endpoints.append(z)
        if replay is not None:
            states.append(replay[0])
            predictions.append(replay[1])
    endpoints = torch.cat(endpoints)
    return (
        model.decode(endpoints, floating_pixels=True) if floating_pixels else model.decode(endpoints),
        endpoints,
        (torch.cat(states), torch.cat(predictions)) if capture_positions else None,
    )


@torch.no_grad()
def generate_eval_batch(model, condition, schedule, seeds, *, floating_pixels):
    shape = (1, *latent_shape(model))
    # Draw each latent with the same shape and seed as the single-image eval path.
    noise = torch.cat([torch.randn(shape, device=model.device, generator=torch.Generator(device=model.device).manual_seed(seed)) for seed in seeds])
    endpoints, _ = denoise(model, condition, schedule, schedule[3] * noise)
    return model.decode(endpoints, floating_pixels=floating_pixels)


@torch.no_grad()
def generate_policy(model, condition, schedule, sampling, kind, positions, generator, *, floating_pixels):
    size = sampling.samples_per_prompt
    single_branch = kind in LONGCAT_SAMPLERS
    noise_count = 1 if single_branch or kind == "dance" else size
    initial = schedule[3] * torch.randn((noise_count, *latent_shape(model)), device=model.device, generator=generator)
    if single_branch:
        step = positions[0]
        times, sigmas, linear_sigmas, scale = schedule
        prefix = times[:step], sigmas[: step + 1], linear_sigmas[: step + 1], scale
        initial, _ = denoise(model, condition, prefix, initial)
    endpoints, records = [], []
    for start, state in zip(range(0, size, sampling.microbatch), initial.expand(size, -1, -1, -1).split(sampling.microbatch), strict=True):
        batch_positions = positions[start : start + len(state)] if kind == "dance" else positions
        endpoint, record = rollout_policy_batch(
            model,
            condition.select([0] * len(state)),
            schedule,
            state,
            kind,
            sampling.noise_level,
            batch_positions,
            generator,
            noise_cap=sampling.get("noise_cap"),
        )
        endpoints.append(endpoint)
        records.append(record)
    endpoints = torch.cat(endpoints)
    return (model.decode(endpoints, floating_pixels=floating_pixels), endpoints, PolicyReplay(*(torch.cat(column) for column in zip(*records, strict=True))))


def score_groups(groups, config, device):
    settings = dict(config)
    scale = settings.pop("pickscore_scale")
    colocated = settings.pop("placement", "http") == "colocate" and dist.is_initialized()

    async def score():
        return await asyncio.gather(*(score_group(images, prompt, settings, source="sdxl/t2i") for prompt, images in groups))

    if colocated:
        dist.barrier()
    rewards = asyncio.run(score())
    if colocated:
        dist.barrier()
    return torch.as_tensor(rewards, dtype=torch.float32, device=device) / scale


def update(
    model,
    learner,
    conditions,
    latents,
    old,
    directions,
    schedule,
    options,
    samples,
    optimizer,
    scaler,
    generator,
    *,
    replay_positions,
    policy=None,
    sampler=None,
    noise_level=None,
    noise_cap=None,
    use_kl_mask=False,
):
    times, sigma, linear_sigma, _ = schedule
    parameters = [p for p in model.transformer.parameters() if p.requires_grad]
    positions = torch.tensor(replay_positions, device=model.device) if policy is None else policy.positions
    replay_count = len(replay_positions) if policy is None else positions.shape[1]
    detach_uncond = options.get("detach_uncond", False)
    single_branch = sampler in LONGCAT_SAMPLERS
    kl_beta = options.reference_kl_beta if single_branch else 0
    geo_multiplier = options.geo_reweight_multiplier if sampler == "longcat_geo" else None
    if single_branch:
        order = torch.randperm(len(directions) * samples, generator=generator)
        windows = ((order, torch.zeros_like(order)),)
    else:
        windows = update_windows(len(directions), samples, replay_count, generator)
    for rows, slots in windows:
        rows, slots = rows.to(model.device), slots.to(model.device)
        schedule_slots = positions[slots] if policy is None else positions[rows, slots]
        optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=model.device)
        for start in range(0, len(rows), options.microbatch):
            end = min(start + options.microbatch, len(rows))
            row, slot = rows[start:end], slots[start:end]
            step = schedule_slots[start:end]
            prompt = row // samples
            z = latents[row, slot]
            sync = learner.no_sync() if dist.is_initialized() and end != len(rows) else nullcontext()
            with sync:
                reference = None
                if kl_beta:
                    with torch.no_grad():
                        model.transformer.disable_adapters()
                        try:
                            ref_eps = model.epsilon(z, times[step], sigma[step], conditions.select(prompt))
                        finally:
                            model.transformer.enable_adapters()
                        reference = policy_transition(
                            z,
                            model.velocity(z, sigma[step], ref_eps),
                            sigma[step],
                            sigma[step + 1],
                            sampler,
                            noise_level,
                            linear_sigma[1],
                            noise_cap,
                        )
                eps = model.epsilon(
                    z,
                    times[step],
                    sigma[step],
                    conditions.select(prompt),
                    learner,
                    detach_uncond=detach_uncond,
                )
                prediction = model.velocity(z, sigma[step], eps)
                if policy is None:
                    loss = velocity_loss(
                        prediction,
                        old[row, slot],
                        directions[prompt],
                        linear_sigma[step],
                        linear_sigma[step + 1],
                        options.reference_noise,
                        options.kl_threshold,
                    )
                else:
                    transition = policy_transition(
                        z,
                        prediction,
                        sigma[step],
                        sigma[step + 1],
                        sampler,
                        noise_level,
                        linear_sigma[1],
                        noise_cap,
                    )
                    loss = policy_loss(
                        transition,
                        policy.observed[row, slot],
                        policy.log_probs[row, slot],
                        policy.means[row, slot],
                        directions.flatten()[row],
                        clip=options.ratio_clip,
                        kl_threshold=options.kl_threshold if use_kl_mask else None,
                        event_dims=EVENT_DIMS,
                    )
                    if single_branch:
                        loss = longcat_loss(
                            loss,
                            transition,
                            reference,
                            linear_sigma[step],
                            linear_sigma[step + 1],
                            kl_beta,
                            geo_multiplier=geo_multiplier,
                        )
                    loss = loss.sum()
                loss = loss / len(rows)
                scaler.scale(loss).backward()
            total += loss.detach()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(parameters, options.grad_clip, error_if_nonfinite=not scaler.is_enabled())
        prior = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        yield total, scaler.get_scale() >= prior


def max_timings(timings, device):
    values = torch.tensor(list(timings.values()), dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(values, op=dist.ReduceOp.MAX)
    return {f"time/{name}_s": value for name, value in zip(timings, values.tolist(), strict=True)}


def eval_images(model, rows, schedule, evaluation, *, floating_pixels):
    groups = []
    for start in range(0, len(rows), evaluation.batch_size):
        batch = rows[start : start + evaluation.batch_size]
        condition = model.encode([row["prompt"] for _, row in batch], guidance_scale=evaluation.guidance_scale)
        seeds = [evaluation.seed + index for index, _ in batch]
        images = generate_eval_batch(
            model,
            condition,
            schedule,
            seeds,
            floating_pixels=floating_pixels,
        )
        groups.extend((row, [image]) for (_, row), image in zip(batch, images, strict=True))
    return groups


def validate_model(model, config, validation, rank, world_size, settings, *, updates, timings, monitor=None):
    eval_start = perf_counter()
    evaluation = config.evaluation
    multi_reward = settings.get("multireward", False)
    if not any(validation.get_task_type(index) == "t2i" for index in range(len(validation))):
        raise ValueError("The validation manifest contains no T2I prompts.")
    schedule = model.schedule(evaluation.sampling_steps)
    selected = preview_indices(validation, evaluation.num_visualizations)
    rows = [(index, validation[index]) for index in range(rank, len(validation), world_size) if validation.get_task_type(index) == "t2i"]
    started = perf_counter()
    groups = eval_images(model, rows, schedule, evaluation, floating_pixels=multi_reward)
    timings["eval_validation_generate"] = perf_counter() - started
    started = perf_counter()
    if multi_reward:
        scores = score_multireward_groups(groups, settings, model.device, source="sdxl/t2i", evaluation=True)
        tags = [row["extra_info"]["metadata"]["tag"] for row, _ in groups]
        metrics = scores.report("eval/validation", tags=tags)
    else:
        rewards = score_groups(((row["prompt"], images) for row, images in groups), settings, model.device)
        totals = torch.stack((rewards.sum(), rewards.new_tensor(rewards.numel())))
        if dist.is_initialized():
            dist.all_reduce(totals)
        metrics = {"eval/validation/reward/pickscore": (totals[0] / totals[1]).item()}
    timings["eval_validation_reward"] = perf_counter() - started

    started = perf_counter()
    previews = eval_previews(rows, groups, selected, "validation", evaluation.seed)
    timings["eval_validation_preview_encode"] = perf_counter() - started
    del groups
    media = {}
    if selected:
        started = perf_counter()
        media = save_eval_previews(
            previews,
            Path(config.training.output_dir),
            updates,
            rank,
            world_size,
            monitor,
            guidance_scale=evaluation.guidance_scale,
        )
        timings["eval_visualization"] = perf_counter() - started
    timings["eval"] = perf_counter() - eval_start
    return metrics, media


def run_training(config):
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    local_size = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    validate_sdxl(config, world_size)
    if local_size > torch.cuda.device_count():
        raise RuntimeError("SDXL DiffusionART requires one CUDA GPU per local rank.")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if world_size > 1:
        dist.init_process_group("nccl", device_id=device)
    try:
        rank = dist.get_rank() if world_size > 1 else 0
        with image_swanlab(config, rank) as monitor:
            train(config, device, rank, world_size, monitor=monitor)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def train(config, device, rank, world_size, *, monitor=None):
    from peft import set_peft_model_state_dict

    options, sampling = config.training, config.sampling
    dataset, rows = training_rows(config, "SDXL")
    validation = OpenGPT4oDataset(config.data.val_files) if config.evaluation.every_updates else None
    multi_reward = config.reward.get("multireward", False)
    if multi_reward:
        for partition in (dataset, validation):
            if partition is not None and any(not row.get("metadata", {}).get("include") or row["metadata"].get("prompt") != row["prompt"] for row in partition.rows):
                raise ValueError("The DiffusionART multi-reward recipe requires annotated GenEval train and validation data.")
    output = Path(options.output_dir)
    resume = options.get("resume")
    if resume is None and any(output.glob("rollout-*")):
        raise FileExistsError(f"Checkpoints already exist in {output}; set training.resume or change training.output_dir.")
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = options.allow_tf32
    torch.backends.cudnn.allow_tf32 = options.allow_tf32
    torch.manual_seed(options.seed)
    model = SDXL(config, device)
    parameters = [p for p in model.transformer.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=options.learning_rate,
        betas=tuple(options.betas),
        eps=options.epsilon,
        weight_decay=options.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=options.precision == "fp16")
    start, updates = 0, 0
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        validate_resume(
            state,
            config,
            dataset,
            world_size,
            runtime_fields=(
                ("evaluation", "batch_size"),
                ("evaluation", "english_val_files"),  # Retired optional field in older GenEval checkpoints.
                ("evaluation", "guidance_scale"),
                ("evaluation", "num_visualizations"),
                ("reward", "multireward_endpoint" if multi_reward else "pickscore_endpoint"),
            ),
        )
        set_peft_model_state_dict(model.transformer, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start, updates = state["rollout"], state["optimizer_updates"]
        del state
    if updates >= options.max_updates:
        return
    learner = model.transformer
    if world_size > 1:
        learner = DistributedDataParallel(learner, device_ids=[device.index], broadcast_buffers=False)
    settings = OmegaConf.to_container(config.reward, resolve=True)
    max_group_std = settings.get("multireward_normalization", "group") == "max_group_std"
    if multi_reward and validation is not None and resume is None:
        timings = {}
        baseline, media = validate_model(model, config, validation, rank, world_size, settings, updates=0, timings=timings, monitor=monitor)
        baseline.update(max_timings(timings, device))
        if rank == 0:
            print(json.dumps({"optimizer_updates": 0, **baseline}), flush=True)
            if monitor is not None:
                monitor.log({"optimizer_updates": 0, **baseline, **media}, step=0)
    per_rank = sampling.prompts_per_rollout // world_size
    indices = prompt_indices(rows, rank, world_size, options.seed, start * per_rank, options.rollouts * per_rank)
    schedule = model.schedule(sampling.steps)
    sampler = SDXL_POLICY_SAMPLERS.get(config.algorithm)
    for rollout in range(start + 1, options.rollouts + 1):
        iteration_start = perf_counter()
        timings = {}
        replay_positions = art_training_positions(options, sampling.steps, rollout) if sampler is None else None
        seed = (options.seed + rollout * world_size + rank) % (2**63)
        rng = torch.Generator(device=device).manual_seed(seed)
        shuffle = torch.Generator().manual_seed(seed)
        prompt_rows = [dataset[index] for index in islice(indices, per_rank)]
        prompts = [row["prompt"] for row in prompt_rows]
        started = perf_counter()
        conditions = model.encode(prompts)
        torch.cuda.synchronize(device)
        timings["rollout_text_encode"] = perf_counter() - started
        started = perf_counter()
        if sampler is None:
            generated = [generate(model, conditions.select([i]), schedule, sampling.samples_per_prompt, rng, capture_positions=replay_positions, floating_pixels=multi_reward) for i in range(per_rank)]
        else:
            generated = [
                generate_policy(
                    model,
                    conditions.select([i]),
                    schedule,
                    sampling,
                    sampler,
                    policy_positions(sampler, sampling.steps, sampling.get("cps_window", 3), sampling.samples_per_prompt, shuffle, device, sde_range=sampling.get("sde_steps_range")),
                    rng,
                    floating_pixels=multi_reward,
                )
                for i in range(per_rank)
            ]
        timings["rollout_generate"] = perf_counter() - started
        if sampler is not None:
            replay_count = generated[0][2].positions.shape[1]
        timings["rollout"] = timings["rollout_text_encode"] + timings["rollout_generate"]
        started = perf_counter()
        if multi_reward:
            scored = score_multireward_groups(zip(prompt_rows, (item[0] for item in generated)), settings, device, source="sdxl/t2i")
            rewards = scored.training_signal(prompts, max_group_std=max_group_std)
            reward_metrics = scored.report("train")
        else:
            rewards = score_groups(zip(prompts, (item[0] for item in generated)), settings, device)
            mean_reward = rewards.mean()
            if dist.is_initialized():
                dist.all_reduce(mean_reward, op=dist.ReduceOp.AVG)
            reward_metrics = {"pickscore": mean_reward.item()}
        timings["reward"] = perf_counter() - started
        started = perf_counter()
        if sampler is None:
            directions = torch.stack([reward_direction(item[1], scores, options.guidance_gain) for item, scores in zip(generated, rewards, strict=True)])
        else:
            advantages = rewards if multi_reward else scalar_advantages(rewards, sampler)
            directions = advantages.clamp(-options.adv_clip, options.adv_clip)
        signal = (directions != 0).any().to(torch.int32)
        if dist.is_initialized():
            dist.all_reduce(signal, op=dist.ReduceOp.MAX)
        has_signal = signal.item() or (sampler in LONGCAT_SAMPLERS and options.reference_kl_beta > 0)
        timings["prepare_update"] = perf_counter() - started
        started = perf_counter()
        before = updates
        losses = []
        if has_signal:
            if sampler is None:
                latents, old = (torch.cat([item[2][column] for item in generated]) for column in range(2))
                policy = None
            else:
                policy = PolicyReplay(
                    *(
                        torch.cat(column)
                        for column in zip(
                            *(item[2] for item in generated),
                            strict=True,
                        )
                    )
                )
                latents, old = policy.states, None
            del generated
            for loss, stepped in update(
                model,
                learner,
                conditions,
                latents,
                old,
                directions,
                schedule,
                options,
                sampling.samples_per_prompt,
                optimizer,
                scaler,
                shuffle,
                replay_positions=replay_positions,
                policy=policy,
                sampler=sampler,
                noise_level=sampling.get("noise_level"),
                noise_cap=sampling.get("noise_cap"),
                use_kl_mask=config.algorithm == "flow_dppo",
            ):
                updates += int(stepped)
                losses.append(loss)
                if updates >= options.max_updates:
                    break
            del latents, old, policy
        else:
            del generated
        loss = torch.stack(losses).mean() if losses else rewards.new_zeros(())
        if dist.is_initialized():
            dist.all_reduce(loss, op=dist.ReduceOp.AVG)
        torch.cuda.synchronize(device)
        timings["update"] = perf_counter() - started
        training_times = max_timings(timings, device)
        if rank == 0:
            print(
                json.dumps(
                    {
                        "rollout": rollout,
                        "optimizer_updates": updates,
                        "replay_positions": replay_positions,
                        **({"replay_steps_per_sample": replay_count} if sampler is not None else {}),
                        **reward_metrics,
                        **training_times,
                        "loss": loss.item(),
                    }
                ),
                flush=True,
            )
        every = config.evaluation.every_updates
        evaluation_metrics, media = {}, {}
        if every and updates // every > before // every:
            eval_timings = {}
            evaluation_metrics, media = validate_model(
                model,
                config,
                validation,
                rank,
                world_size,
                settings,
                updates=updates,
                timings=eval_timings,
                monitor=monitor,
            )
            evaluation_metrics.update(max_timings(eval_timings, device))
            if rank == 0:
                print(json.dumps({"optimizer_updates": updates, **evaluation_metrics}), flush=True)
        done = updates >= options.max_updates
        checkpoint = updates // options.checkpoint_every > before // options.checkpoint_every
        finished = {}
        if rank == 0 and (checkpoint or done or rollout == options.rollouts):
            started = perf_counter()
            path = save_checkpoint(model, optimizer, None, config, output, rollout, updates, dataset.fingerprint, scaler=scaler)
            finished["time/checkpoint_s"] = perf_counter() - started
            print(f"Checkpoint saved to {path}", flush=True)
        finished["time/iteration_s"] = perf_counter() - iteration_start
        if rank == 0:
            print(json.dumps({"rollout": rollout, **finished}), flush=True)
        if monitor is not None:
            metrics = {
                "optimizer_updates": updates,
                "train/loss": loss.item(),
                **reward_metrics,
                **training_times,
                **evaluation_metrics,
                **finished,
                **media,
            }
            monitor.log(metrics, step=rollout)
        if done:
            return
    raise RuntimeError(f"Reached training.rollouts before completing the optimizer update budget ({updates}/{options.max_updates}).")
