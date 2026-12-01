import os

from lightx2v.models.runners.minimax_h3.config import load_config as load_h3_config


def load_config(deployment_config):
    variants = {"remake": "fl2av", "swap": "ref2av", "removal": "ref2av"}
    mode = deployment_config.get("edit_mode")
    if mode not in variants:
        raise ValueError(f"minimax_h3_edit requires edit_mode set to one of {tuple(variants)}, got {mode!r}")
    if deployment_config.get("model_variant") != variants[mode]:
        raise ValueError(f"edit_mode={mode!r} requires model_variant={variants[mode]!r}")
    adapters = [adapter | {"path": os.path.join(deployment_config["model_path"], adapter["path"])} for adapter in deployment_config.get("lora_configs", ())]
    return load_h3_config(deployment_config | {"lora_configs": adapters})
