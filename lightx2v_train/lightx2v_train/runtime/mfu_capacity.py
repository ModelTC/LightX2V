"""Capacity lookup shared by training and offline comparison. No accelerator imports."""

import math
import re
from pathlib import Path

import yaml


def _profile_key(name):
    # Ascend reports the 910B family with model suffixes such as B1 and B2C.
    compact = re.sub(r"[\s_-]", "", name).lower()
    if re.fullmatch(r"(?:huawei)?(?:ascend)?910b(?:[1-9]c?)?", compact):
        return "Ascend910B"
    return name


def _capacity(options, key):
    value = options.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"logging.mfu.{key} must be a positive number in TFLOP/s.")
    return float(value)


def resolve_capacities(options, dtype, device_name, world_size, local_size, *, wan=False):
    """Resolve measured capacity for the exact card count. Explicit values win."""
    peak = _capacity(options, "peak_tflops_per_device")
    measured = _capacity(options, "measured_tflops_per_device")
    total = _capacity(options, "measured_total_tflops")
    if measured is not None and total is not None:
        raise ValueError("Specify either measured_total_tflops or measured_tflops_per_device, not both.")
    if measured is not None:
        total = measured * world_size
    peak_source = "override" if peak else None
    measured_source = "override" if total else None
    if str(dtype).lower() in {"bf16", "bfloat16", "torch.bfloat16"} and (peak is None or total is None):
        table = yaml.safe_load(Path(__file__).with_name("mfu_bf16.yaml").read_text(encoding="utf-8"))
        profile = table["devices"].get(_profile_key(device_name))
        if profile:
            if peak is None:
                peak = _capacity(profile, "peak_tflops_per_device")
                peak_source = profile["peak_source"] if peak else None
            if total is None and local_size == world_size:
                if wan:
                    # Use the video nodes' measurements with the common project ratings.
                    video = yaml.safe_load(Path(__file__).with_name("mfu_wan_bf16.yaml").read_text(encoding="utf-8"))
                    profile = video["devices"].get(_profile_key(device_name), {})
                entry = profile.get("measured_by_world_size", {}).get(world_size)
                if entry:
                    total = _capacity(entry, "measured_total_tflops")
                    measured_source = profile.get("benchmark_file", "calibrated")
    return {
        "device_name": device_name,
        "nominal_tflops_per_device": peak,
        "nominal_total_tflops": peak * world_size if peak else None,
        "peak_tflops_per_device": peak,
        "peak_total_tflops": peak * world_size if peak else None,
        "measured_tflops_per_device": total / world_size if total else None,
        "measured_total_tflops": total,
        "peak_source": peak_source,
        "measured_source": measured_source,
    }
