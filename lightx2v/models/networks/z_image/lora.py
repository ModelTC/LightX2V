"""Adapt Z-Image LoRA checkpoints for merged and separate inference."""

import json
import math
import os

import torch
from safetensors import safe_open

from lightx2v.common.checkpoint.lora import LoRALoader
from lightx2v.models.networks.lora_adapter import LoraAdapter


def prepare_lora_weights(model, path, weights):
    with safe_open(path, framework="pt", device="cpu") as source:
        metadata = json.loads((source.metadata() or {}).get("lora_adapter_metadata", "{}"))
        if len(source.keys()) != len(weights):
            raise ValueError(f"Duplicate Z-Image LoRA keys after prefix removal: {path}")
    if any(metadata.get("transformer." + key) for key in ("use_rslora", "use_dora", "alpha_pattern")):
        raise ValueError("Z-Image LoRA does not support rsLoRA, DoRA or alpha_pattern")

    path = os.path.abspath(path)
    configs = model.config.get("lora_configs") or ()
    alpha = next((item.get("alpha") for item in configs if os.path.abspath(item["path"]) == path), None)
    if alpha is None:
        alpha = metadata.get("transformer.lora_alpha")

    factors = {}
    for name, tensor in weights.items():
        key = name.replace(".default.weight", ".weight").replace(".lora.", ".lora_")
        if key.endswith((".lora_up", ".lora_down")):
            key += ".weight"
        if key in factors:
            raise ValueError(f"Duplicate Z-Image LoRA tensor: {key}")
        factors[key] = tensor

    shapes = None
    if not model.dit_quantized and not model.lazy_load:
        if model.config.get("lora_mode", "merge") == "separate":
            shapes = model._lora_weight_shapes
        else:
            shapes = {key: tensor.shape for key, tensor in model.original_weight_dict.items()}

    loader = LoRALoader()
    normalized = {key: factors.pop(key) for key in loader.extract_lora_diffs(factors).values()}
    if normalized and model.config.get("lora_mode") == "separate":
        raise ValueError("Use lora_mode='merge' for Z-Image direct weight deltas")
    for key, pair in loader.extract_lora_pairs(factors).items():
        down, up = factors.pop(pair["down_key"]), factors.pop(pair["up_key"])
        if down.ndim != 2 or up.ndim != 2 or down.shape[0] < 1 or down.shape[0] != up.shape[1]:
            raise ValueError(f"Invalid Z-Image LoRA pair shapes: {key}")
        if shapes is not None and shapes.get(key) != (up.shape[0], down.shape[1]):
            raise ValueError(f"Z-Image LoRA target or shape mismatch: {key}")

        # MMWeight registers separate branches by the target's canonical name.
        target = key.removesuffix(".weight")
        normalized[target + ".lora_down.weight"] = down
        normalized[target + ".lora_up.weight"] = up
        factors.pop(pair["base_key"] + ".alpha", None)
        pair_alpha = pair["alpha"] if pair["alpha"] is not None else alpha
        if pair_alpha is None:
            continue
        pair_alpha = float(pair_alpha)
        if not math.isfinite(pair_alpha) or pair_alpha <= 0:
            raise ValueError(f"Z-Image LoRA requires a positive finite alpha: {key}")
        normalized[target + ".alpha"] = torch.tensor(pair_alpha, dtype=torch.float32, device=down.device)

    if factors or not normalized:
        raise ValueError(f"Unsupported or incomplete Z-Image LoRA factors in {path}")
    return normalized


class ZImageLoraAdapter(LoraAdapter):
    def _load_lora_file(self, file_path):
        return self.model._load_lora_file(file_path, dtype=self.lora_dtype)
