"""W8A8 path on ROCm: Triton for FP8 on RDNA4, native AITER otherwise. RDNA-specific weights use their own registry entries."""

import torch

from lightx2v_platform.base.amd_rocm import is_rdna4


def validate_fp8(device=None):
    if is_rdna4(torch.cuda.current_device() if device is None else device):
        from . import rdna4_fp8  # noqa: F401  # needs Triton, not AITER

        return

    import aiter

    if not hasattr(aiter, "gemm_a8w8_CK"):
        raise RuntimeError("FP8 requires AITER with gemm_a8w8_CK on ROCm")


def fp8_quantize(x, qmax=448.0, eps=1e-12):
    if is_rdna4(x.device):
        from .rdna4_fp8 import quantize

        return quantize(x, qmax, eps)

    import aiter

    if qmax == 448.0 and eps == 1e-12:
        q, scale = aiter.pertoken_quant(x, quant_dtype=aiter.dtypes.fp8)
        return q, scale.reshape(-1, 1)
    scale = x.float().abs().amax(-1, keepdim=True).clamp_min(eps) / qmax
    return (x.float() / scale).clamp(-qmax, qmax).to(torch.float8_e4m3fn), scale


def int8_quantize(x):
    import aiter

    q, scale = aiter.pertoken_quant(x, quant_dtype=torch.int8)
    return q, scale.reshape(-1, 1)


def _scaled_mm(a, b, scale_a, scale_b, out_dtype, bias=None):
    import aiter

    # AITER takes the weight as [N, K] and assumes that it is contiguous.
    return aiter.gemm_a8w8_CK(a, b.t().contiguous(), scale_a, scale_b, bias, out_dtype)


int8_scaled_mm = _scaled_mm


def fp8_scaled_mm(a, b, scale_a, scale_b, out_dtype, bias=None):
    if is_rdna4(a.device):
        from .rdna4_fp8 import scaled_mm

        return scaled_mm(a, b, scale_a, scale_b, out_dtype, bias)
    return _scaled_mm(a, b, scale_a, scale_b, out_dtype, bias)


def _linear(quantize, scaled_mm, x, b, scale_b, bias, out_dtype):
    a, scale_a = quantize(x.reshape(-1, x.shape[-1]))
    y = scaled_mm(a, b, scale_a, scale_b, out_dtype or x.dtype, bias)
    return y.view(*x.shape[:-1], b.shape[1])


def fp8_linear(x, b, scale_b, bias=None, out_dtype=None):
    return _linear(fp8_quantize, fp8_scaled_mm, x, b, scale_b, bias, out_dtype)


def int8_linear(x, b, scale_b, bias=None, out_dtype=None):
    return _linear(int8_quantize, int8_scaled_mm, x, b, scale_b, bias, out_dtype)
