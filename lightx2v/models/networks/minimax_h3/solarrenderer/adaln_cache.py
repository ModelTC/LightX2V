"""Solar's fixed schedules and adapter identity for the shared H3 AdaLN cache."""

import math
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from .lora import read_pairs


def cache_plan(config):
    from lightx2v.models.schedulers.solarrenderer.scheduler import shifted_sigmas

    from ..adaln_profiles import AdaLNCachePlan

    if int(config["infer_steps"]) != 4:
        raise ValueError("Solar AdaLN cache requires the released four-step schedule")
    video = np.float32(1) - shifted_sigmas(4, 12)[:-1]
    batches = {}

    def add(name, values):
        # Match SolarScheduler._set_times: FP32 NumPy unique, separately for
        # every batch size. Pooling timesteps can change GEMM rounding.
        batches[name] = torch.from_numpy(np.unique(np.asarray(values, dtype=np.float32)))

    profiles = ["causal_text", "causal_no_text"]
    for profile in profiles:
        fixed = [0.999, 1.0] if profile == "causal_text" else [0.999]
        for step, v in enumerate(video):
            add(f"{profile}_step_{step}", [v, *fixed])
        add(f"{profile}_clean", fixed)
    return AdaLNCachePlan(cache_name="causal_04steps", profiles=profiles, timesteps=batches)


def adapter_identities(config):
    """Guard the base-only tables against future modulation-changing adapters."""
    identities = []
    for entry in config["lora_configs"]:
        path = Path(entry["path"]).expanduser().resolve()
        stat = path.stat()
        strength = float(entry.get("strength", 1.0))
        if not math.isfinite(strength):
            raise ValueError("Solar LoRA strength must be finite")
        with safe_open(path, framework="pt", device="cpu") as source:
            prefixes, alpha, _ = read_pairs(source)
            affected = [p for p in prefixes if p.startswith(("time_embedder.", "norm_out.")) or ".adaln_proj." in p]
            if affected:
                raise ValueError(f"Solar AdaLN cache requires adapters without modulation targets; disable use_adaln_cache for {path}: {affected}")
        identities.append({"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "strength": strength, "alpha": alpha})
    return identities
