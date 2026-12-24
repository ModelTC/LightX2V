"""Grouped T2I rollouts, replay, and evaluation for few-step training."""

import json
import os
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel

from lightx2v_rl.algorithms.diffusionart import art_training_positions, reward_direction, update_windows, velocity_loss
from lightx2v_rl.algorithms.fewstep.advantages import compute_weighted_advantages
from lightx2v_rl.algorithms.fewstep.bridge import bridge_step, euler_step
from lightx2v_rl.algorithms.fewstep.image_config import pickscore_placement
from lightx2v_rl.algorithms.fewstep.objective import compute_policy_loss
from lightx2v_rl.data.opengpt4o import OpenGPT4oDataset
from lightx2v_rl.paths import repository_path
from lightx2v_rl.rewards.assets import DEFAULT_ASSETS_ROOT
from lightx2v_rl.training.eval_previews import encode_eval_preview, preview_indices, save_eval_previews
from lightx2v_rl.training.image_common import (
    prompt_indices,
    save_checkpoint,
    score_training_group,
    training_rows,
    validate_resume,
)
from lightx2v_rl.training.image_multireward import MultiRewardScores, score_multireward_groups


def prepare_reward(config, device, rank):
    settings = OmegaConf.to_container(config, resolve=True)
    placement = pickscore_placement(settings)
    settings.pop("pickscore_placement", None)
    if placement == "rank" and settings.get("pickscore_weight", 0):
        from lightx2v_rl.rewards.pickscore import PickScore

        root = Path(repository_path(os.environ.get("LIGHTX2V_RL_REWARD_ASSETS") or DEFAULT_ASSETS_ROOT))
        scorer = PickScore(root / "PickScore_v1", root / "PickScore-processor", device=device)
        scorer.load()
        print(f"Rank {rank}: PickScore loaded on rollout device {device}", flush=True)
        settings["local_pickscore"] = scorer.score_image
    return settings


@torch.no_grad()
def rollout_group(model, embeddings, group_size, index, fewstep, generator):
    images, replay = [], []
    for _ in range(group_size):
        state = model.initial_state(generator)
        for step, (sigma, next_sigma) in enumerate(zip(model.sigmas[:-1], model.sigmas[1:])):
            prediction = model.predict(state, sigma, embeddings)
            if step == index:
                transition = bridge_step(prediction, state, sigma, next_sigma, config=fewstep, generator=generator)
                replay.append((state, transition))
                state = transition.next_sample
            else:
                state = euler_step(prediction, state, sigma, next_sigma)
        images.append(model.decode(state))
    return images, replay


@torch.no_grad()
def longcat_geo_rollout(model, embeddings, group_size, index, fewstep, generator, *, floating_pixels):
    prefix = model.initial_state(generator)
    for sigma, next_sigma in zip(model.sigmas[:index], model.sigmas[1 : index + 1], strict=True):
        prefix = euler_step(model.predict(prefix, sigma, embeddings), prefix, sigma, next_sigma)
    sigma, next_sigma = model.sigmas[index : index + 2]
    prediction = model.predict(prefix, sigma, embeddings)
    images, replay = [], []
    for _ in range(group_size):
        transition = bridge_step(prediction, prefix, sigma, next_sigma, config=fewstep, generator=generator)
        replay.append((prefix, transition))
        state = transition.next_sample
        for sigma_after, next_after in zip(model.sigmas[index + 1 : -1], model.sigmas[index + 2 :], strict=True):
            state = euler_step(model.predict(state, sigma_after, embeddings), state, sigma_after, next_after)
        images.append(model.decode(state, floating_pixels=floating_pixels))
    return images, replay


def replay_loss(model, learner, embeddings, state, observed, advantage, index, fewstep):
    sigma, next_sigma = model.sigmas[index : index + 2]
    reference_transition = None
    if fewstep.kl_beta > 0:
        # The reference is the frozen pre-trained backbone with LoRA disabled.
        with torch.no_grad():
            model.transformer.disable_adapters()
            try:
                reference = model.predict(state, sigma, embeddings)
            finally:
                model.transformer.enable_adapters()
            reference_transition = bridge_step(reference, state, sigma, next_sigma, config=fewstep, next_sample=observed.next_sample)
    prediction = model.predict(state, sigma, embeddings, learner)
    current = bridge_step(prediction, state, sigma, next_sigma, config=fewstep, next_sample=observed.next_sample)
    return compute_policy_loss(
        new_log_probs=current.log_prob,
        old_log_probs=observed.log_prob,
        advantages=advantage,
        sigma=sigma,
        next_sigma=next_sigma,
        config=fewstep,
        transition_mean=current.mean,
        reference_mean=reference_transition.mean if reference_transition is not None else None,
        transition_std=current.std,
    ).loss


@torch.no_grad()
def art_rollout_group(model, embeddings, group_size, positions, generator, *, floating_pixels=False, sigmas=None):
    sigmas = model.sigmas if sigmas is None else sigmas
    endpoints, replay = [], []
    for _ in range(group_size):
        state = model.initial_state(generator)
        records = []
        for step, (sigma, next_sigma) in enumerate(zip(sigmas[:-1], sigmas[1:])):
            velocity = model.predict(state, sigma, embeddings)
            if step in positions:
                records.append((state, velocity))
            state = euler_step(velocity, state, sigma, next_sigma)
        replay.append(records)
        endpoints.append(state)
    images = [model.decode(state, floating_pixels=True) if floating_pixels else model.decode(state) for state in endpoints]
    return images, torch.cat(endpoints), replay


@torch.no_grad()
def evaluate_geneval(
    model,
    validation,
    evaluation,
    sigmas,
    reward_config,
    rank,
    world_size,
    *,
    source,
    selected=(),
):
    started = perf_counter()
    scores, tags, previews = [], [], []
    geneval_only = evaluation.get("geneval_only", False)
    # Bound decoded pixels in host memory while keeping scoring collectives aligned.
    chunk_size = 16 * world_size
    for start in range(0, len(validation), chunk_size):
        groups = []
        for index in range(start + rank, min(start + chunk_size, len(validation)), world_size):
            example = validation[index]
            seed = evaluation.seed + index
            generator = torch.Generator(device=model.device).manual_seed(seed)
            images, _, _ = art_rollout_group(
                model,
                model.encode(example["prompt"]),
                1,
                (),
                generator,
                floating_pixels=True,
                sigmas=sigmas,
            )
            groups.append((example, images))
            tags.append(example["extra_info"]["metadata"]["tag"])
            if index in selected:
                previews.append(encode_eval_preview("validation", index, seed, example["prompt"], images[0]))
        scores.append(
            score_multireward_groups(
                groups,
                reward_config,
                model.device,
                evaluation=True,
                geneval_only=geneval_only,
                source=source,
            )
        )
    combined = MultiRewardScores(
        torch.cat([part.raw for part in scores]),
        torch.cat([part.diagnostics for part in scores]),
        names=scores[0].names,
    )
    metrics = combined.report("eval/validation", tags=tags)
    metrics["time/eval_s"] = perf_counter() - started
    return metrics, previews


def art_update(model, learner, embeddings, endpoints, replay, positions, rewards, options, optimizer, parameters, generator, *, on_update=None):
    direction = reward_direction(endpoints, rewards, options.guidance_gain).unsqueeze(0)
    losses, grad_norms, updates = [], [], 0
    for rows, slots in update_windows(1, len(replay), len(positions), generator):
        optimizer.zero_grad(set_to_none=True)
        total = rewards.new_zeros(())
        for i, (row, slot) in enumerate(zip(rows.tolist(), slots.tolist(), strict=True), 1):
            state, old = replay[row][slot]
            step = positions[slot]
            sigma, next_sigma = model.sigmas[step : step + 2]
            sync = learner.no_sync() if dist.is_initialized() and i < len(rows) else nullcontext()
            with sync:
                # Z-Image's Euler velocity already uses the noise-minus-clean convention.
                prediction = model.predict(state, sigma, embeddings, learner)
                loss = velocity_loss(
                    prediction,
                    old,
                    direction,
                    sigma,
                    next_sigma,
                    options.reference_noise,
                    options.kl_threshold,
                ) / len(rows)
                loss.backward()
            total += loss.detach()
        grad_norm = torch.nn.utils.clip_grad_norm_(parameters, options.grad_clip, error_if_nonfinite=True)
        if grad_norm > 0:
            optimizer.step()
            updates += 1
            if on_update is not None:
                on_update(updates)
        losses.append(total)
        grad_norms.append(grad_norm)
    return torch.stack(losses).mean(), torch.stack(grad_norms).mean(), updates


def train_prompt_groups(config, fewstep, device, rank, world_size, *, model_factory, monitor=None):
    from peft import set_peft_model_state_dict

    options = config.training
    is_longcat_geo = config.get("algorithm") == "longcat_geo"
    is_qwen = config.backend == "qwen_image_2512"
    model_name = "Qwen-Image-2512" if is_qwen else "Z-Image-Turbo"
    source = f"{config.backend}/t2i"
    dataset, rows = training_rows(config, model_name)
    multi_reward = config.reward.get("multireward", False)
    if multi_reward and any(not example.get("metadata", {}).get("include") or example["metadata"].get("prompt") != example["prompt"] for example in dataset.rows):
        raise ValueError(f"{model_name} GenEval training requires annotated prompts.")
    evaluation = config.get("evaluation")
    every = evaluation.every_updates if evaluation is not None else 0
    validation = OpenGPT4oDataset(config.data.val_files) if every else None
    if validation is not None and (
        not len(validation)
        or any(
            example["task_type"] != "t2i" or not example.get("metadata", {}).get("include") or not example["metadata"].get("tag") or example["metadata"].get("prompt") != example["prompt"]
            for example in validation.rows
        )
    ):
        raise ValueError(f"{model_name} evaluation requires an annotated GenEval T2I validation set.")
    output = Path(options.output_dir)
    resume = options.get("resume")
    if resume is None and any(output.glob("rollout-*")):
        raise FileExistsError(f"Checkpoints already exist in {output}; set training.resume or change training.output_dir.")
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(options.seed)
    model = model_factory(config, device)
    parameters = [parameter for parameter in model.transformer.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=options.learning_rate, weight_decay=options.weight_decay)
    start, updates = 0, 0
    if resume is not None:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        validate_resume(
            state,
            config,
            dataset,
            world_size,
            runtime_fields=(("reward", "multireward_endpoint"), ("evaluation", None)) if multi_reward else (),
        )
        set_peft_model_state_dict(model.transformer, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        start, updates = state["rollout"], state["optimizer_updates"]
        del state

    learner = model.transformer
    if world_size > 1:
        learner = DistributedDataParallel(
            learner,
            device_ids=[device.index] if config.training.get("gpus_per_replica", 1) == 1 else None,
            broadcast_buffers=False,
            init_sync=not is_qwen,
        )
    reward_config = OmegaConf.to_container(config.reward, resolve=True) if multi_reward else prepare_reward(config.reward, device, rank)
    max_group_std = reward_config.get("multireward_normalization") == "max_group_std"
    train_geneval_only = reward_config.get("train_geneval_only", False)
    on_update = None
    if validation is not None:
        selected = preview_indices(validation, evaluation.get("num_visualizations", 32))
        eval_sigmas = model.sigmas if evaluation.sampling_steps == config.sampling.steps else model.schedule(evaluation.sampling_steps)

        def evaluate(step):
            metrics, previews = evaluate_geneval(
                model,
                validation,
                evaluation,
                eval_sigmas,
                reward_config,
                rank,
                world_size,
                selected=selected,
                source=source,
            )
            if selected:
                save_eval_previews(
                    previews,
                    output,
                    step,
                    rank,
                    world_size,
                    monitor=None,
                    guidance_scale=evaluation.guidance_scale,
                )
            if rank == 0:
                print(json.dumps({"optimizer_updates": step, **metrics}), flush=True)
                if monitor is not None:
                    monitor.log({"eval/optimizer_updates": step, **metrics}, step=step)

        def on_update(successful):
            step = updates + successful
            if step % every == 0:
                evaluate(step)

        if resume is None:
            evaluate(0)
    size = config.sampling.group_size
    indices = prompt_indices(rows, rank, world_size, options.seed, start, options.rollouts)
    for number, row in enumerate(indices, start + 1):
        seed = (options.seed + number * world_size + rank) % (2**63)
        generator = torch.Generator(device=device).manual_seed(seed)
        example = dataset[row]
        prompt = example["prompt"]
        embeddings = model.encode(prompt)
        if is_longcat_geo:
            first, last = config.sampling.sde_steps_range
            index = int(torch.randint(first, last + 1, (), generator=torch.Generator().manual_seed(seed)))
            images, records = longcat_geo_rollout(
                model,
                embeddings,
                size,
                index,
                fewstep,
                generator,
                floating_pixels=multi_reward,
            )
            selection = {"bridge_index": index}
        elif fewstep is None:
            positions = art_training_positions(
                options,
                config.sampling.steps,
                number,
                high_noise_pool_size=options.get("high_noise_pool_size", 4),
            )
            images, endpoints, records = art_rollout_group(
                model,
                embeddings,
                size,
                positions,
                generator,
                floating_pixels=multi_reward,
            )
            selection = {"replay_positions": positions}
        else:
            train_step_count = config.sampling.steps - 1
            index = (number - 1) % train_step_count if fewstep.cycle_train_idx else train_step_count - 1
            images, records = rollout_group(model, embeddings, size, index, fewstep, generator)
            selection = {"bridge_index": index}
        reward_metrics = {}
        if multi_reward:
            scores = score_multireward_groups(
                [(example, images)],
                reward_config,
                device,
                geneval_only=train_geneval_only,
                source=source,
            )
            rewards = scores.training_signal([prompt], max_group_std=max_group_std)[0]
            reward_metrics = scores.report("train")
        else:
            scores = score_training_group(images, prompt, reward_config, source=source)
            rewards = torch.tensor(scores, device=device, dtype=torch.float32)
        if fewstep is None:
            total_loss, grad_norm, successful = art_update(
                model,
                learner,
                embeddings,
                endpoints,
                records,
                positions,
                rewards,
                options,
                optimizer,
                parameters,
                torch.Generator().manual_seed(seed),
                on_update=on_update,
            )
            updates += successful
        else:
            advantages = (
                rewards
                if multi_reward
                else compute_weighted_advantages(
                    {"score": rewards},
                    [row] * size,
                    {"score": 1.0},
                )
            )
            optimizer.zero_grad(set_to_none=True)
            total_loss = torch.zeros((), device=device)
            for sample, (state, observed) in enumerate(records):
                sync = learner.no_sync() if world_size > 1 and sample + 1 < size else nullcontext()
                with sync:
                    loss = (
                        replay_loss(
                            model,
                            learner,
                            embeddings,
                            state,
                            observed,
                            advantages[sample : sample + 1],
                            index,
                            fewstep,
                        )
                        / size
                    )
                    loss.backward()
                total_loss += loss.detach()
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, options.grad_clip, error_if_nonfinite=True)
            if grad_norm > 0:
                optimizer.step()
                if on_update is not None:
                    on_update(1)
                updates += 1
        metrics = torch.stack((rewards.mean(), rewards.std(correction=0), total_loss, grad_norm))
        if world_size > 1:
            dist.all_reduce(metrics, op=dist.ReduceOp.AVG)
        if rank == 0:
            reward, reward_std, loss, grad = metrics.tolist()
            print(
                json.dumps(
                    {
                        "rollout": number,
                        **selection,
                        "optimizer_updates": updates,
                        "reward": reward_metrics.get("train/reward", reward),
                        "reward_std": reward_std,
                        "loss": loss,
                        "grad_norm": grad,
                        **reward_metrics,
                    }
                ),
                flush=True,
            )
            if monitor is not None:
                monitor.log(
                    {
                        "optimizer_updates": updates,
                        "train/reward": reward,
                        "train/reward_std": reward_std,
                        "train/loss": loss,
                        "optim/grad_norm": grad,
                        **reward_metrics,
                    },
                    step=number,
                )
            if number % options.checkpoint_every == 0 or number == options.rollouts:
                checkpoint = save_checkpoint(model, optimizer, None, config, output, number, updates, dataset.fingerprint)
                print(f"Checkpoint saved to {checkpoint}", flush=True)
