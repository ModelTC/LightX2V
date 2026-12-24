"""Precision and calibration rules shared by checkpoint readers and CPU preload."""

import torch


def keep_fp32_weight_scale(key, scheme):
    return key.endswith("weight_scale") and scheme in ("int8-metal", "int8-triton", "int8-rocm", "fp8-musa", "fp8-iluvatar")


def quantized_checkpoint_dtype(key, source_dtype, infer_dtype, sensitive_dtype, sensitive_layers, *, keep_fp32_scale):
    if keep_fp32_scale:
        return torch.float32
    if source_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return source_dtype
    if infer_dtype != sensitive_dtype and any(pattern in key for pattern in sensitive_layers):
        return sensitive_dtype
    return infer_dtype


def load_nvfp4_calibration(path):
    calibration = torch.load(path, map_location="cpu", weights_only=True)
    return {key.replace(".weight", ".input_absmax"): value for key, value in calibration["absmax"].items()}
