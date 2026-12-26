"""Qwen-Image-2.1 block linear conversion for FP16 accumulation."""

from lightx2v.common.checkpoint.quantized import QWEN_IMAGE_21_QUANTIZATION_PROFILE, fp8_checkpoint_metadata, quantize_fp8_weight


class QwenImage21FP8F16AccumQuantization:
    def __init__(self, model_type):
        if model_type != "qwen_image_21_dit":
            raise ValueError(f"{QWEN_IMAGE_21_QUANTIZATION_PROFILE} requires model_type=qwen_image_21_dit")
        self.count = 0

    @property
    def metadata(self):
        return {"format": "pt", **fp8_checkpoint_metadata(QWEN_IMAGE_21_QUANTIZATION_PROFILE)}

    def quantize_weight(self, name, weight, default_quantize):
        quantized, scales = quantize_fp8_weight(weight)
        self.count += 1
        return quantized, scales, {}

    def validate(self):
        if self.count != 224:
            raise ValueError(f"Expected 224 Qwen-Image-2.1 block linears, got {self.count}")
