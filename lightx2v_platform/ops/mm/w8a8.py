"""One W8A8 contract: [M, K] activations and a [K, N] transposed weight view."""

from lightx2v_platform.base import global_var

if global_var.PLATFORM == "amd_rocm":
    from .amd_rocm.w8a8 import fp8_linear, fp8_quantize, fp8_scaled_mm, int8_linear, int8_quantize, int8_scaled_mm, validate_fp8
elif global_var.PLATFORM == "musa":
    from .mthreads_musa.w8a8 import fp8_linear, fp8_quantize, fp8_scaled_mm, validate_fp8
    from .nvidia import int8_linear, int8_quantize, int8_scaled_mm
else:
    from .nvidia import fp8_linear, fp8_quantize, fp8_scaled_mm, int8_linear, int8_quantize, int8_scaled_mm, validate_fp8


def fp8_group128_quantize(x):
    """DeepGEMM needs one FP32 scale for every group along K."""
    if x.ndim != 2 or x.shape[1] % 128:
        raise ValueError(f"Expected [M, K] with K divisible by 128, got {x.shape}")
    m, k = x.shape
    quantized, scales = fp8_quantize(x.reshape(-1, 128), eps=1e-10)
    return quantized.reshape(m, k), scales.reshape(m, k // 128)


__all__ = [
    "fp8_group128_quantize",
    "fp8_linear",
    "fp8_quantize",
    "fp8_scaled_mm",
    "int8_linear",
    "int8_quantize",
    "int8_scaled_mm",
    "validate_fp8",
]
