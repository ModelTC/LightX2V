import os
from pathlib import Path

from safetensors import safe_open

from lightx2v.models.runners.minimax_h3.config import load_config as load_h3_config

REFERENCE_EDIT_MODES = ("motion_transfer", "character_swap")


def load_config(deployment_config):
    variants = {"remake": "fl2av", "swap": "ref2av", "removal": "ref2av", **dict.fromkeys(REFERENCE_EDIT_MODES, "ref2av")}
    mode = deployment_config.get("edit_mode")
    if mode not in variants:
        raise ValueError(f"minimax_h3_edit requires edit_mode set to one of {tuple(variants)}, got {mode!r}")
    if deployment_config.get("model_variant") != variants[mode]:
        raise ValueError(f"edit_mode={mode!r} requires model_variant={variants[mode]!r}")
    if mode in REFERENCE_EDIT_MODES:
        if deployment_config.get("lora_configs"):
            raise ValueError("Reference editing uses an offline merge. Put the adapters in premerged_loras.")
        model_path = Path(deployment_config["model_path"])
        checkpoint = model_path / deployment_config["dit_original_ckpt"]
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Prepared H3 editing checkpoint not found: {checkpoint}. Run tools/convert/prepare_minimax_h3_edit.py first.")
        if not deployment_config.get("use_adaln_cache"):
            raise ValueError("The pruned H3 editing checkpoint requires use_adaln_cache=true.")
        adapters = [(Path(adapter["path"]).name, float(adapter["strength"])) for adapter in deployment_config["premerged_loras"]]
        with safe_open(checkpoint, framework="pt", device="cpu") as source:
            metadata = source.metadata() or {}
        if metadata.get("original") != Path(deployment_config["hybrid_checkpoint"]).name or metadata.get("lora") != repr(adapters):
            raise ValueError(f"The base model or LoRA recipe in {checkpoint} differs from the selected edit config. Re-run the preparation command with --overwrite.")
        cache_dir = model_path / Path(deployment_config["adaln_cache_dir"]).expanduser()
        return load_h3_config(deployment_config | {"dit_original_ckpt": str(checkpoint), "adaln_cache_dir": str(cache_dir)})
    adapters = [adapter | {"path": os.path.join(deployment_config["model_path"], adapter["path"])} for adapter in deployment_config.get("lora_configs", ())]
    return load_h3_config(deployment_config | {"lora_configs": adapters})
