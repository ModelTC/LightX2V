"""Match and merge LoRA factors and direct weight deltas."""

import json
import math
import os
import re
from collections.abc import Container

import torch
from loguru import logger
from safetensors import safe_open

_LORA_SUFFIXES = {
    ".lora_up.weight": ".lora_down.weight",
    "_lora.up.weight": "_lora.down.weight",
    ".lora_B.weight": ".lora_A.weight",
    ".lora.up.weight": ".lora.down.weight",
    ".lora_B": ".lora_A",
    ".lora_linear_layer.up.weight": ".lora_linear_layer.down.weight",
    ".lora_B.default.weight": ".lora_A.default.weight",
}

_DIFF_SUFFIXES = {".diff": ".weight", ".diff_b": ".bias", ".diff_m": ".modulation"}


def normalize_lora_key(key: str) -> str:
    """Map a separate adapter's checkpoint key to its inference name."""
    for prefix in ("diffusion_model.", "transformer.", "model.diffusion_model."):
        if key.startswith(prefix):
            key = key.removeprefix(prefix)
            break
    return key.replace("lora_A", "lora_down").replace("lora_B", "lora_up")


def prepare_diffusers_lora(path, weights, lora_configs, *, allow_diffs=False):
    """Normalize Diffusers factors after the base loader has stripped the component prefix."""
    normalized = {}
    for name, tensor in weights.items():
        key = name.replace(".default.weight", ".weight").replace(".lora.", ".lora_")
        if key.endswith((".lora_up", ".lora_down")):
            key += ".weight"
        if key in normalized:
            raise ValueError(f"Duplicate LoRA tensor after normalization: {key}")
        normalized[key] = tensor

    with safe_open(path, framework="pt", device="cpu") as source:
        metadata = json.loads((source.metadata() or {}).get("lora_adapter_metadata", "{}"))
    if any(metadata.get("transformer." + key) for key in ("use_rslora", "use_dora", "alpha_pattern")):
        raise ValueError("Transformer LoRA does not support rsLoRA, DoRA or alpha_pattern")
    path = os.path.abspath(path)
    alpha = next((item.get("alpha") for item in lora_configs or () if os.path.abspath(item["path"]) == path), None)
    if alpha is None:
        alpha = metadata.get("transformer.lora_alpha")

    loader = LoRALoader()
    pairs = loader.extract_lora_pairs(normalized)
    expected = set(loader.extract_lora_diffs(normalized).values()) if allow_diffs else set()
    for key, pair in pairs.items():
        alpha_key = pair["base_key"] + ".alpha"
        expected.update((pair["down_key"], pair["up_key"], alpha_key))
        down, up = normalized[pair["down_key"]], normalized[pair["up_key"]]
        if down.ndim != 2 or up.ndim != 2 or down.shape[0] < 1 or down.shape[0] != up.shape[1]:
            raise ValueError(f"Invalid LoRA pair shapes: {key}")
        pair_alpha = pair["alpha"] if pair["alpha"] is not None else alpha
        if pair_alpha is None:
            continue
        pair_alpha = float(pair_alpha)
        if not math.isfinite(pair_alpha) or pair_alpha <= 0:
            raise ValueError(f"LoRA requires a positive finite alpha: {key}")
        normalized[alpha_key] = torch.tensor(pair_alpha, dtype=torch.float32, device=down.device)

    if not expected or normalized.keys() - expected:
        raise ValueError(f"Unsupported or incomplete LoRA factors in {path}")
    return normalized, pairs


class LoRALoader:
    def __init__(self, key_mapping_rules: list[tuple[str, str]] | None = None, *, target_keys: Container[str] = ()):
        self.compiled_rules = [(re.compile(pattern), replacement) for pattern, replacement in key_mapping_rules or ()]
        self.target_keys = target_keys

    def _get_model_key(self, base_key: str, suffix: str) -> str:
        key = base_key + suffix
        if key in self.target_keys:
            return key
        for prefix in ("diffusion_model.", "model.", "unet."):
            if base_key.startswith(prefix):
                key = key.removeprefix(prefix)
                break
        for pattern, replacement in self.compiled_rules:
            key = pattern.sub(replacement, key)
        return key

    def extract_lora_pairs(self, lora_weights: dict) -> dict[str, dict]:
        """Map complete up/down pairs to their target model weights."""
        pairs = {}
        for key in lora_weights:
            for up_suffix, down_suffix in _LORA_SUFFIXES.items():
                if not key.endswith(up_suffix):
                    continue
                base_key = key.removesuffix(up_suffix)
                down_key = base_key + down_suffix
                if down_key not in lora_weights or base_key + ".lora_mid.weight" in lora_weights:
                    break
                model_key = self._get_model_key(base_key, ".weight")
                if model_key in pairs:
                    raise ValueError(f"Multiple LoRA pairs target {model_key}: {pairs[model_key]['up_key']} and {key}")
                alpha = lora_weights.get(base_key + ".alpha")
                if alpha is not None:
                    alpha = alpha.item()
                    if not math.isfinite(alpha):
                        raise ValueError(f"LoRA alpha for {base_key} must be finite, got {alpha}")
                pairs[model_key] = {
                    "base_key": base_key,
                    "up_key": key,
                    "down_key": down_key,
                    "alpha": alpha,
                }
                break
        return pairs

    def extract_lora_diffs(self, lora_weights: dict) -> dict[str, str]:
        diffs = {}
        for key in lora_weights:
            for suffix, target in _DIFF_SUFFIXES.items():
                if key.endswith(suffix):
                    model_key = self._get_model_key(key.removesuffix(suffix), target)
                    if model_key in diffs:
                        raise ValueError(f"Multiple LoRA diffs target {model_key}: {diffs[model_key]} and {key}")
                    if model_key:
                        diffs[model_key] = key
                    break
        return diffs

    def apply_lora(
        self,
        weight_dict: dict[str, torch.Tensor],
        lora_weights: dict[str, torch.Tensor],
        alpha: float = None,
        strength: float = 1.0,
        lora_dtype: torch.dtype | None = None,
        *,
        raise_on_error: bool = False,
    ) -> int:
        """
        Apply LoRA weights to model weights.

        Args:
            weight_dict: The model weights dictionary (will be modified in place)
            lora_weights: The LoRA weights dictionary
            alpha: Global alpha scaling factor
            strength: Additional strength factor for LoRA deltas
            lora_dtype: LoRA computation dtype; None uses each base weight's dtype
            raise_on_error: Propagate errors for matched weights. Unmatched keys are still skipped.

        Returns:
            Number of LoRA weights successfully applied
        """
        return self.apply_parsed_lora(
            weight_dict,
            lora_weights,
            self.extract_lora_pairs(lora_weights),
            self.extract_lora_diffs(lora_weights),
            alpha=alpha,
            strength=strength,
            lora_dtype=lora_dtype,
            raise_on_error=raise_on_error,
        )

    @staticmethod
    def apply_parsed_lora(weight_dict, lora_weights, lora_pairs, lora_diffs, *, alpha, strength, lora_dtype=None, raise_on_error=False) -> int:
        """Merge the same pairs and direct deltas a caller inspected before applying them."""
        strength = 1.0 if strength is None else float(strength)
        if alpha is not None and not math.isfinite(alpha):
            raise ValueError(f"LoRA alpha must be finite, got {alpha}")
        if not math.isfinite(strength):
            raise ValueError(f"LoRA strength must be finite, got {strength}")

        applied_count = 0
        used_lora_keys = set()

        # Apply LoRA pairs (matrix multiplication)
        for model_key, pair_info in lora_pairs.items():
            if model_key not in weight_dict:
                logger.debug(f"Model key not found: {model_key}")
                continue

            param = weight_dict[model_key]
            up_key = pair_info["up_key"]
            down_key = pair_info["down_key"]

            used_lora_keys.update((up_key, down_key))

            try:
                merge_dtype = param.dtype if lora_dtype is None else lora_dtype
                lora_up = lora_weights[up_key].to(param.device, merge_dtype)
                lora_down = lora_weights[down_key].to(param.device, merge_dtype)

                if lora_up.ndim != 2 or lora_down.ndim != 2 or lora_down.shape[0] == 0 or param.shape != (lora_up.shape[0], lora_down.shape[1]):
                    raise ValueError("LoRA factors do not match the target matrix")
                pair_alpha = pair_info["alpha"] if pair_info["alpha"] is not None else alpha
                lora_scale = 1 if pair_alpha is None else pair_alpha / lora_down.shape[0]
                with torch.autocast(device_type=param.device.type, enabled=False):
                    lora_delta = torch.mm(lora_up, lora_down) * lora_scale
                param.data.copy_(param.data + lora_delta * strength)
                applied_count += 1
            except Exception as e:
                logger.warning(f"Failed to apply LoRA pair for {model_key}: {e}")
                logger.warning(f"  Shapes - param: {param.shape}, down: {lora_weights[down_key].shape}, up: {lora_weights[up_key].shape}")
                if raise_on_error:
                    raise

        # Apply diff weights (direct addition)
        for model_key, diff_key in lora_diffs.items():
            if model_key not in weight_dict:
                logger.debug(f"Model key not found for diff: {model_key}")
                continue

            param = weight_dict[model_key]

            used_lora_keys.add(diff_key)

            try:
                lora_diff = lora_weights[diff_key].to(param.device, param.dtype if lora_dtype is None else lora_dtype)
                if lora_diff.shape != param.shape:
                    raise ValueError(f"Expected shape {param.shape}, got {lora_diff.shape}")
                if alpha is not None:
                    lora_diff = lora_diff * alpha
                param.data.copy_(param.data + lora_diff * strength)
                applied_count += 1
            except Exception as e:
                logger.warning(f"Failed to apply LoRA diff for {model_key}: {e}")
                if raise_on_error:
                    raise

        # Warn about unused keys
        all_lora_keys = {k for k in lora_weights if not k.endswith(".alpha")}
        unused_lora_keys = all_lora_keys - used_lora_keys

        if unused_lora_keys:
            logger.warning(f"Found {len(unused_lora_keys)} unused LoRA weights - this may indicate key mismatch:")
            for key in list(unused_lora_keys)[:10]:  # Show first 10
                logger.warning(f"  Unused: {key}")
            if len(unused_lora_keys) > 10:
                logger.warning(f"  ... and {len(unused_lora_keys) - 10} more")

        if applied_count:
            logger.debug(f"Applied {applied_count} LoRA weight adjustments out of {len(lora_pairs) + len(lora_diffs)} possible")
        elif lora_pairs or lora_diffs:
            logger.error("No LoRA weights were applied! Check for key name mismatches.")
            logger.info("Model weight keys sample: " + str(list(weight_dict.keys())[:5]))
            logger.info("LoRA pairs keys sample: " + str(list(lora_pairs.keys())[:5]))
            logger.info("LoRA diffs keys sample: " + str(list(lora_diffs.keys())[:5]))

        return applied_count
