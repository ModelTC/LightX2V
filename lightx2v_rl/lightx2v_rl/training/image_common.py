"""Shared T2I prompt sampling, reward calls, and LoRA checkpoints."""

import asyncio
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.utils.data import DistributedSampler

from lightx2v_rl.data.opengpt4o import OpenGPT4oDataset
from lightx2v_rl.rewards.image_client import compute_score


async def score_group(images, prompt, reward_config, *, source="qwen_image_2512/t2i", return_components=False):
    scores = await asyncio.gather(*(compute_score(source, image, prompt, {"task_type": "t2i"}, **reward_config) for image in images))
    return scores if return_components else [score["score"] for score in scores]


def score_training_group(images, prompt, reward_config, *, source="qwen_image_2512/t2i", return_components=False):
    settings = dict(reward_config)
    shared_pool = settings.pop("placement", "http") == "colocate"
    if shared_pool and dist.is_initialized():
        dist.barrier()
    scores = asyncio.run(score_group(images, prompt, settings, source=source, return_components=return_components))
    if shared_pool and dist.is_initialized():
        dist.barrier()
    return scores


def save_checkpoint(model, optimizer, shadow, config, output, completed, updates, dataset_fingerprint, *, scaler=None):
    from peft import get_peft_model_state_dict

    destination = output / f"rollout-{completed:06d}"
    with tempfile.TemporaryDirectory(prefix=".checkpoint-", dir=output) as directory:
        path = Path(directory) / "export"
        path.mkdir()
        model.save_adapter(path)
        state = {
            "rollout": completed,
            "optimizer_updates": updates,
            "adapter": get_peft_model_state_dict(model.transformer),
            "optimizer": optimizer.state_dict(),
            "ema": shadow,
            "config": OmegaConf.to_container(config, resolve=True),
            "dataset_fingerprint": dataset_fingerprint,
            "world_size": dist.get_world_size() if dist.is_initialized() else 1,
        }
        if scaler is not None:
            state["scaler"] = scaler.state_dict()
        torch.save(state, path / "training_state.pt")
        path.rename(destination)
    return destination


def training_rows(config, model_name="Qwen-Image-2512"):
    dataset = OpenGPT4oDataset(config.data.train_files)
    rows = [index for index in range(len(dataset)) if dataset.get_task_type(index) == "t2i"]
    if not rows:
        raise ValueError(f"{model_name} requires one or more T2I prompts in data.train_files.")
    return dataset, rows


def prompt_indices(rows, rank, world_size, seed, start, stop):
    sampler = DistributedSampler(rows, num_replicas=world_size, rank=rank, shuffle=True, seed=seed)
    per_epoch = len(sampler)
    while start < stop:
        epoch, offset = divmod(start, per_epoch)
        sampler.set_epoch(epoch)
        indices = list(sampler)
        for position in range(offset, min(per_epoch, offset + stop - start)):
            yield rows[indices[position]]
            start += 1


def validate_resume(state, config, dataset, world_size, *, runtime_fields=()):
    old_config = state["config"]
    new_config = OmegaConf.to_container(config, resolve=True)
    # Older training-only recipes did not record a validation manifest.
    if "val_files" not in old_config["data"] and not (new_config.get("evaluation") or {}).get("every_updates"):
        new_config["data"].pop("val_files", None)
    for current in (old_config, new_config):
        for field in ("resume", "output_dir", "rollouts", "checkpoint_every"):
            current["training"].pop(field, None)
        for section, field in runtime_fields:
            if field is None:
                current.pop(section, None)
            else:
                current[section].pop(field, None)
    if old_config != new_config or state["world_size"] != world_size:
        raise ValueError("Resume requires the original training configuration and world size.")
    if state["dataset_fingerprint"] != dataset.fingerprint:
        raise ValueError("The prompt manifests changed since this checkpoint.")
    if state["rollout"] >= config.training.rollouts:
        raise ValueError("training.rollouts must exceed the checkpoint's completed rollout count.")
