"""Convert original Wan UMT5 linears to the FP8-F16 reduced-range contract."""

import re

import torch

from lightx2v.common.checkpoint.quantized import T5_QUANTIZATION_PROFILE, fp8_checkpoint_metadata, quantize_fp8_weight

_LINEAR = re.compile(r"blocks\.(\d+)\.(attn\.[qkvo]|ffn\.(?:fc[12]|gate\.0))\.weight")
_BLOCK_LINEARS = {"attn.q", "attn.k", "attn.v", "attn.o", "ffn.fc1", "ffn.fc2", "ffn.gate.0"}


class T5FP8F16AccumQuantization:
    def __init__(self, model_type):
        if model_type != "wan_t5":
            raise ValueError(f"{T5_QUANTIZATION_PROFILE} requires model_type=wan_t5")
        self.linears = {}

    @property
    def metadata(self):
        return {"format": "pt", **fp8_checkpoint_metadata(T5_QUANTIZATION_PROFILE), "quantized_linears": str(sum(map(len, self.linears.values())))}

    def quantize_weight(self, name, weight, default_quantize):
        match = _LINEAR.fullmatch(name)
        if match is None:
            raise ValueError(f"Unexpected UMT5 linear for {T5_QUANTIZATION_PROFILE}: {name}")
        block, linear = match.groups()
        seen = self.linears.setdefault(int(block), set())
        if linear in seen:
            raise ValueError(f"UMT5 linear is duplicated: {name}")
        if weight.numel() == 0 or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise ValueError(f"{name} must be an original nonempty floating-point matrix, got {weight.dtype} {tuple(weight.shape)}")
        quantized, scales = quantize_fp8_weight(weight)
        if not torch.isfinite(scales).all():
            raise ValueError(f"{name} contains nonfinite values")
        seen.add(linear)
        return quantized, scales, {}

    def validate(self):
        if not self.linears:
            raise ValueError("No UMT5 linears were selected for FP8-F16 accumulation conversion")
        for block, linears in self.linears.items():
            missing = _BLOCK_LINEARS - linears
            if missing:
                raise ValueError(f"UMT5 block {block} is missing linears: {sorted(missing)}")
