"""Native AITER W8A8 path on ROCm. RDNA-specific weights use their own registry entries."""

import torch


def validate_fp8(device=None):
    import aiter

    if not hasattr(aiter, "gemm_a8w8_CK"):
        raise RuntimeError("FP8 requires AITER with gemm_a8w8_CK on ROCm")


def fp8_quantize(x, qmax=448.0, eps=1e-12):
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

    return aiter.gemm_a8w8_CK(a, b, scale_a, scale_b, bias, out_dtype)


fp8_scaled_mm = int8_scaled_mm = _scaled_mm


def _linear(quantize, x, b, scale_b, bias, out_dtype):
    a, scale_a = quantize(x.reshape(-1, x.shape[-1]))
    y = _scaled_mm(a, b, scale_a, scale_b, out_dtype or x.dtype, bias)
    return y.view(*x.shape[:-1], b.shape[1])


def fp8_linear(x, b, scale_b, bias=None, out_dtype=None):
    return _linear(fp8_quantize, x, b, scale_b, bias, out_dtype)


def int8_linear(x, b, scale_b, bias=None, out_dtype=None):
    return _linear(int8_quantize, x, b, scale_b, bias, out_dtype)
