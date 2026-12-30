import os

from .npu_layer_norm import NpuLayerNormWeight
from .npu_rms_norm import NpuRmsNormWeight
from .qwen_image_21_npu_rms_norm import QwenImage21NpuRmsNormWeight

__all__ = ["NpuRmsNormWeight", "NpuLayerNormWeight", "QwenImage21NpuRmsNormWeight"]

if os.getenv("LIGHTX2V_SDXL_ASCEND_MIXED_LN") == "1":
    from .sdxl import SDXLMixedLayerNorm  # noqa: F401
