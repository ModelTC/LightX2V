import math

import torch

from lightx2v_platform.ops.mm import w8a8
from lightx2v_platform.ops.nvidia_cuda import cuda_gemm


def fp8_accum_gemm(accum_dtype=torch.float16):
    if accum_dtype == torch.float32:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
            raise RuntimeError("The dedicated FP8-F32 accumulation extension requires SM90")
        gemm = cuda_gemm()
        if not getattr(gemm, "FP8_F32_ACCUM_MM_AVAILABLE", False):
            raise RuntimeError("FP8-F32 accumulation requires the SM90 lightx2v-kernel-nvidia-cuda extension")
        return gemm.cutlass_scaled_fp8_mm_f32_accum
    if accum_dtype != torch.float16:
        raise ValueError(f"Unsupported FP8 accumulator dtype: {accum_dtype}")
    reason = fp8_f16_accum_mm_unavailable_reason()
    if reason is not None:
        raise RuntimeError(reason)
    return cuda_gemm().cutlass_scaled_fp8_mm_f16_accum


def fp8_f16_accum_mm_unavailable_reason():
    if not torch.cuda.is_available():
        return "CUDA is unavailable"
    capability = torch.cuda.get_device_capability()
    if capability not in ((9, 0), (12, 0)):
        return f"SM90 or SM120 is required, but the current CUDA capability is SM{capability[0]}{capability[1]}"
    try:
        available = getattr(cuda_gemm(), "FP8_F16_ACCUM_MM_AVAILABLE", False)
    except ImportError as exc:
        return f"FP8-F16 accumulation requires lightx2v-kernel-nvidia-cuda ({exc})"
    if not available:
        return "The installed LightX2V CUDA extension lacks FP8-F16 accumulation"
    return None


def fp8_f16_accum_mm_available():
    return fp8_f16_accum_mm_unavailable_reason() is None


def validate_fp8_f16_accum_qmax(activation_qmax):
    activation_qmax = float(activation_qmax)
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    if not math.isfinite(activation_qmax) or not 0 < activation_qmax <= fp8_max:
        raise ValueError(f"FP8 activation qmax must be finite and in (0, {fp8_max}], got {activation_qmax}")
    return activation_qmax


def fp8_f16_accum_linear(input_tensor, weight, weight_scale, bias, activation_qmax, gemm=None, *, return_quantized=False):
    if gemm is None:
        gemm = fp8_accum_gemm()
    input_shape = input_tensor.shape
    input_matrix = input_tensor.reshape(-1, input_shape[-1])
    quantized, activation_scale = w8a8.fp8_quantize(input_matrix, qmax=activation_qmax, eps=1e-8)
    output = gemm(
        quantized,
        weight,
        activation_scale,
        weight_scale.float(),
        input_tensor.dtype,
        bias,
    )
    output = output.view(*input_shape[:-1], weight.shape[1])
    if return_quantized:
        return output, quantized.view(input_shape), activation_scale.view(input_shape[:-1])
    return output
