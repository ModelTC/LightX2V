"""Wan block linear conversion for the SM120 FP16 accumulator contract."""

import torch

from lightx2v.common.checkpoint.quantized import WAN_QUANTIZATION_PROFILE, fp8_checkpoint_metadata, quantize_fp8_weight


class WanFP8F16AccumQuantization:
    def __init__(self, model_type):
        if model_type not in {"wan_dit", "self_forcing"}:
            raise ValueError(f"{WAN_QUANTIZATION_PROFILE} requires model_type=wan_dit or self_forcing")
        self.count = 0

    @property
    def metadata(self):
        return {"format": "pt", **fp8_checkpoint_metadata(WAN_QUANTIZATION_PROFILE)}

    def quantize_weight(self, name, weight, default_quantize):
        if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise ValueError(f"{name} must be an original floating-point weight, got {weight.dtype}")
        quantized, scales = quantize_fp8_weight(weight)
        if not torch.isfinite(scales).all():
            raise ValueError(f"{name} contains nonfinite values")
        self.count += 1
        return quantized, scales, {}

    def validate(self):
        if self.count == 0:
            raise ValueError("No Wan block linears were selected for FP8-F16 accumulation conversion")
