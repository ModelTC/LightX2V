"""Single-rank D-OPSD restart state. Save only at complete optimizer boundaries."""

import json
import random
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml
from loguru import logger

from lightx2v_train.runtime.checkpoint import parse_checkpoint_iteration
from lightx2v_train.runtime.monitor import config_without_secrets

_MARKER = "d_opsd-v1"


def _complete(folder):
    marker = folder / "_SUCCESS"
    state = folder / "training_state.pt"
    if not folder.name.startswith("checkpoint-") or not folder.name[11:].isdigit() or folder.is_symlink():
        return False
    if not marker.is_file() or marker.is_symlink() or not state.is_file() or state.is_symlink():
        return False
    version = marker.read_bytes().strip()
    if version.startswith(b"d_opsd-") and version != _MARKER.encode():
        raise ValueError(f"Unsupported D-OPSD checkpoint version at {folder}.")
    return version == _MARKER.encode()


def completed_checkpoints(root):
    checkpoints = []
    for path in Path(root).glob("checkpoint-*"):
        if _complete(path):
            checkpoints.append(path)
        else:
            logger.warning("[d_opsd] ignoring incomplete or unrelated checkpoint {}", path)
    return sorted(checkpoints, key=parse_checkpoint_iteration)


def _sampler(loader):
    sampler = loader.sampler
    if loader.num_workers != 0 or not all(hasattr(sampler, method) for method in ("state_dict", "load_state_dict")):
        raise ValueError("Exact D-OPSD resume requires a stateful sampler and num_workers=0 (no prefetch).")
    return sampler


def _signature(trainer):
    """Fields that determine the next update. A constant LR run may extend its horizon."""
    options = asdict(trainer.options)
    options.pop("export_student")
    training = {key: trainer.training_config.get(key) for key in ("method", "train_type", "lora", "optimizer", "gradient_checkpointing", "allow_tf32")}
    if trainer.lora_target_modules is None:
        training["lora"] = {**trainer._get_lora_config(), "target_modules": list(trainer.model.lora_targets)}
    return {
        "model": trainer.model_config,
        "training": training,
        "gradient_accumulation_iters": trainer.gradient_accumulation_iters,
        "max_grad_norm": trainer.max_grad_norm,
        "lr_scheduler": trainer.lr_scheduler_name,
        "lr_warmup_iters": trainer.lr_warmup_iters,
        "lr_horizon": None if trainer.lr_scheduler_name == "constant" else trainer.max_train_iters,
        "d_opsd": options,
    }


def _capture_rng():
    # Store NumPy's array as plain integers so torch.load(weights_only=True) suffices.
    algo, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algo, keys.tolist(), pos, has_gauss, cached),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }


def _restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])


def _snapshot(trainer, iteration):
    if iteration != trainer.ema.updates or any(p.grad is not None for p in trainer.trainable_params):
        raise RuntimeError("D-OPSD checkpoint requested outside an optimizer/EMA boundary.")
    pairs = trainer.ema.pairs
    return {
        "version": 1,
        "iteration": iteration,
        "world_size": 1,
        "signature": _signature(trainer),
        "student": {name: s.detach() for name, (s, _) in pairs.items()},
        "teacher": {name: t.detach() for name, (_, t) in pairs.items()},
        "masters": {name: p.detach() for name, p in zip(pairs, trainer.masters, strict=True)},
        "ema": trainer.ema.shadow,
        "ema_steps": trainer.ema.updates,
        "optimizer": trainer.optimizer.state_dict(),
        "lr_scheduler": trainer.lr_scheduler.state_dict(),
        "sampler": _sampler(trainer.dataloader_train).state_dict(),
        "rng": _capture_rng(),
    }


def save_training_state(trainer, iteration, limit):
    root = Path(trainer.output_train_dir)
    root.mkdir(parents=True, exist_ok=True)
    final = root / f"checkpoint-{iteration:09d}"
    if final.exists() or final.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {final}")
    snapshot = _snapshot(trainer, iteration)
    staging = Path(tempfile.mkdtemp(dir=root, prefix=".d_opsd-"))
    try:
        torch.save(snapshot, staging / "training_state.pt")
        # Record effective settings including any overrides from the launching code.
        (staging / "config.yaml").write_text(yaml.safe_dump(config_without_secrets(trainer.config), sort_keys=False))
        if trainer.validation_due(iteration):
            (staging / "validation.json").write_text(json.dumps(trainer.validation_plan()))
        if trainer.options.export_student:
            trainer.model.save_lora_weights(staging, adapter_name="student", weights_subdir="student_lora")
        (staging / "_SUCCESS").write_text(_MARKER + "\n")
        staging.rename(final)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
        _restore_rng(snapshot["rng"])
    logger.info("[d_opsd] saved step {} to {}", iteration, final)
    # Apply retention only after publication, only to completed D-OPSD directories.
    if limit:
        previous = [p for p in completed_checkpoints(root) if parse_checkpoint_iteration(p) < iteration]
        for old in previous[: max(0, len(previous) + 1 - limit)]:
            shutil.rmtree(old)
    return final


@torch.no_grad()
def restore_training_state(trainer, directory):
    folder = Path(directory)
    path = folder / "training_state.pt"
    if not _complete(folder):
        raise FileNotFoundError(f"Incomplete or unrelated D-OPSD checkpoint: {folder}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    trainer._validate_checkpoint_metadata(state, path, folder)
    if state["version"] != 1 or state["signature"] != _signature(trainer):
        raise ValueError(f"Incompatible D-OPSD configuration or checkpoint version: {path}")
    step = state["iteration"]
    if step != state["ema_steps"] or step != state["lr_scheduler"]["last_epoch"] or step > trainer.max_train_iters:
        raise ValueError(f"Invalid saved optimizer, EMA or scheduler step {step}")
    pairs = trainer.ema.pairs
    names = list(pairs)
    # Checkpoints saved before in-place injection used PeftModel parameter names.
    legacy_names = [f"base_model.model.{name}" for name in names]
    for key in ("student", "teacher", "masters", "ema"):
        saved_names = list(state[key])
        if saved_names == legacy_names:
            state[key] = dict(zip(names, state[key].values(), strict=True))
        elif saved_names != names:
            raise ValueError(f"{key} adapter names or parameter order changed.")
    _sampler(trainer.dataloader_train).load_state_dict(state["sampler"])
    for (name, (student, teacher)), master in zip(pairs.items(), trainer.masters, strict=True):
        for key, target in (("student", student), ("teacher", teacher), ("masters", master), ("ema", trainer.ema.shadow[name])):
            value = state[key][name]
            if value.shape != target.shape or value.dtype != target.dtype:
                raise ValueError(f"Bad tensor {key}.{name} in {path}")
            target.copy_(value)
    trainer.ema.updates = step
    trainer.optimizer.load_state_dict(state["optimizer"])
    trainer.lr_scheduler.load_state_dict(state["lr_scheduler"])
    plan = folder / "validation.json"
    trainer.resume_validation = trainer.validation_due(step) and plan.is_file() and json.loads(plan.read_text()) == trainer.validation_plan()
    _restore_rng(state["rng"])
    logger.info("[d_opsd] restored {} from {}, next step {}", step, folder, step + 1)
    return step
