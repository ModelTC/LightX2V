from pathlib import Path

import yaml
from omegaconf import OmegaConf


def validate_block_indices(indices, block_count, option):
    if not isinstance(indices, list) or any(type(i) is not int or not 0 <= i < block_count for i in indices):
        raise ValueError(f"{option} must be a list of zero-based block indices below {block_count}.")
    if len(set(indices)) != len(indices):
        raise ValueError(f"{option} contains duplicate block indices.")
    return set(indices)


def checkpoint_block_indices(indices, block_count):
    """Resolve a list or a half-open range in forward block order."""
    option = "gradient_checkpointing_blocks"
    if indices is None:
        return set(range(block_count))
    if isinstance(indices, dict):
        start = int(indices.get("start", 0))
        end = int(indices.get("end", block_count))
        if not 0 <= start <= end <= block_count:
            raise ValueError(f"{option} range must satisfy 0 <= start <= end <= {block_count}.")
        return set(range(start, end))
    return validate_block_indices(indices, block_count, option)


def configured_training_fusions(config, option, *, full_sft_default=False):
    """Select this model's extra fusions for the current training mode."""
    training = config.get("training")
    if training is None:
        return []
    ops = config.get("runtime", {}).get("ops", {})
    if training.get("train_type") == "full":
        enabled = ops.get("enable_full_sft_fusions", full_sft_default)
        if not isinstance(enabled, bool):
            raise ValueError("runtime.ops.enable_full_sft_fusions must be a boolean.")
        if not enabled:
            return []
    return ops.get(option, [])


def load_config(path: str):
    resolved = Path(path).resolve()
    with resolved.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    config = OmegaConf.create(raw)
    result = OmegaConf.to_container(config, resolve=True)
    result["config_path"] = str(resolved)
    return result
