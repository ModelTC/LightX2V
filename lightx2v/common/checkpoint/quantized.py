"""Quantized checkpoint formats shared by converters, model loaders and CPU preload."""

from pathlib import Path

import torch
from safetensors import safe_open

WEIGHT_QMAX = 14.0
ACTIVATION_QMAX = 7.0

WAN_QUANTIZATION_PROFILE = "wan-ar-fp8-f16-accum"
T5_QUANTIZATION_PROFILE = "wan-t5-fp8-f16-accum"
QWEN_IMAGE_21_QUANTIZATION_PROFILE = "qwen-image-21-fp8-f16-accum"
H3_QUANTIZATION_PROFILE = "h3-fp8-f16-accum"
EDENLIVE_PROXY_QUANTIZATION_PROFILE = "edenlive-proxy-fp8-f16-accum"


def _fp8_limits(profile):
    if profile in (WAN_QUANTIZATION_PROFILE, QWEN_IMAGE_21_QUANTIZATION_PROFILE, H3_QUANTIZATION_PROFILE):
        return {"weight_qmax": WEIGHT_QMAX}
    if profile in (T5_QUANTIZATION_PROFILE, EDENLIVE_PROXY_QUANTIZATION_PROFILE):
        return {"weight_qmax": WEIGHT_QMAX, "activation_qmax": ACTIVATION_QMAX}
    raise ValueError(f"Unknown FP8-F16 checkpoint profile: {profile!r}")


def fp8_checkpoint_metadata(profile):
    return {"quantization_profile": profile, **{key: str(value) for key, value in _fp8_limits(profile).items()}}


def validate_fp8_metadata(metadata, *, profile, subject):
    limits = _fp8_limits(profile)
    metadata = metadata or {}
    actual_profile = metadata.get("quantization_profile")
    if actual_profile != profile:
        raise ValueError(f"{subject} requires quantization_profile={profile!r}, got {actual_profile!r}")

    for name, expected in limits.items():
        try:
            actual = float(metadata.get(name))
        except (TypeError, ValueError):
            actual = None
        if actual != expected:
            raise ValueError(f"{subject} requires {name}={expected}, got {metadata.get(name)!r}")


def validate_fp8_checkpoint(checkpoint_path, *, profile):
    """Check the metadata of every shard before loading any weights."""
    path = Path(checkpoint_path)
    files = [path] if path.is_file() else sorted(path.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No safetensors checkpoint found: {path}")

    for filename in files:
        with safe_open(filename, framework="pt", device="cpu") as checkpoint:
            validate_fp8_metadata(checkpoint.metadata(), profile=profile, subject=filename)


def quantize_fp8_weight(weight):
    """Encode a reduced-range FP8 matrix with per-row FP32 scales."""
    # Normalize in a private buffer even when the source is already FP32.
    values = weight.to(torch.float32, copy=True)
    scales = values.abs().amax(dim=1, keepdim=True).clamp_min_(1e-8).div_(WEIGHT_QMAX)
    values.div_(scales).clamp_(-WEIGHT_QMAX, WEIGHT_QMAX)
    return values.to(torch.float8_e4m3fn), scales


def quantized_checkpoint_dtype(key, source_dtype, infer_dtype, sensitive_dtype, sensitive_layers, *, scheme):
    if key.endswith("weight_scale") and scheme in ("fp8-triton", "int8-triton", "int8-metal", "int8-rocm", "fp8-musa"):
        return torch.float32
    if source_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return source_dtype
    if infer_dtype != sensitive_dtype and any(pattern in key for pattern in sensitive_layers):
        return sensitive_dtype
    return infer_dtype


def load_nvfp4_calibration(path):
    calibration = torch.load(path, map_location="cpu", weights_only=True)
    return {key.replace(".weight", ".input_absmax"): value for key, value in calibration["absmax"].items()}
