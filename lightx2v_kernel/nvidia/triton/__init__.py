"""NVIDIA Triton kernels. No CUDA extension is required."""

from .hardware import validate_fp8
from .norm import rms_norm
from .w8a8 import fp8_linear, fp8_quantize, fp8_scaled_mm, int8_linear, int8_quantize, int8_scaled_mm

__all__ = ["fp8_linear", "fp8_quantize", "fp8_scaled_mm", "int8_linear", "int8_quantize", "int8_scaled_mm", "validate_fp8", "rms_norm"]
