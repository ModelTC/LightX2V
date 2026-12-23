"""Merge both released Solar adapters with one final checkpoint-dtype rounding."""

import math
from contextlib import ExitStack

import torch
import torch.distributed as dist
from loguru import logger
from safetensors import safe_open


def read_pairs(source):
    keys = set(source.keys())
    suffix = ".lora_A.weight"
    prefixes = sorted(key[: -len(suffix)] for key in keys if key.endswith(suffix))
    expected = {name + ending for name in prefixes for ending in (suffix, ".lora_B.weight")}
    if not prefixes or keys != expected:
        raise ValueError("Solar LoRA must contain paired .lora_A.weight / .lora_B.weight tensors")
    metadata = source.metadata() or {}
    alpha = float(metadata.get("alpha", 384))
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError(f"Invalid Solar LoRA alpha: {alpha}")
    for name in prefixes:
        a = source.get_slice(name + suffix).get_shape()
        b = source.get_slice(name + ".lora_B.weight").get_shape()
        if len(a) != 2 or len(b) != 2 or a[0] != b[1] or not a[0]:
            raise ValueError(f"Invalid Solar LoRA factors: {name}, {a}, {b}")
    return prefixes, alpha, metadata


def merge_pair(weight, factors):
    """Match upstream's concatenated FP32 factors, including alpha/rank scaling."""
    downs = torch.cat([a.float() for a, _, _ in factors], dim=0)
    ups = torch.cat([b.float() * scale for _, b, scale in factors], dim=1)
    return (weight.float() + ups @ downs).to(weight.dtype)


@torch.no_grad()
def merge_solar_loras(weights, config):
    with ExitStack() as stack:
        sources = [stack.enter_context(safe_open(item["path"], framework="pt", device="cpu")) for item in config["lora_configs"]]
        parsed = [read_pairs(source) for source in sources]
        if parsed[0][0] != parsed[1][0]:
            raise ValueError("Solar four-step/control adapters must cover the same linear layers")
        for index, (_, _, metadata) in enumerate(parsed):
            role = metadata.get("role", "").lower()
            if role and (("causal" in role) != (config["model_variant"] == "causal")):
                raise ValueError("Solar adapter metadata does not match model_variant")
            if role and ("four-step" if index == 0 else "control") not in role:
                raise ValueError("lora_configs order must be four-step, then control")
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            for index, prefix in enumerate(parsed[0][0]):
                key = prefix + ".weight"
                if key not in weights:
                    raise ValueError(f"Solar adapter target is absent from checkpoint: {key}")
                parameter = weights[key]
                device = parameter.device if parameter.is_cuda else torch.device("cuda", torch.cuda.current_device())
                factors = []
                for source, (_, alpha, _), entry in zip(sources, parsed, config["lora_configs"]):
                    down = source.get_tensor(prefix + ".lora_A.weight").to(device)
                    up = source.get_tensor(prefix + ".lora_B.weight").to(device)
                    if (up.shape[0], down.shape[1]) != tuple(parameter.shape):
                        raise ValueError(f"Solar adapter shape mismatch at {key}")
                    factors.append((down, up, alpha / down.shape[0] * float(entry.get("strength", 1.0))))
                parameter.copy_(merge_pair(parameter.to(device), factors))
                del factors, down, up
                if (index + 1) % 52 == 0 and (not dist.is_initialized() or dist.get_rank() == 0):
                    logger.info("Solar joint LoRA merge: {}/{} linear weights", index + 1, len(parsed[0][0]))
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32
