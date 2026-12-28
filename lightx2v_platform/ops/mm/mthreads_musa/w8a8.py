# SPDX-License-Identifier: Apache-2.0
"""Adapt the framework's transposed W8A8 weights to MUSA row-wise scaled MM."""

import torch

from .fp8_scaled_mm import fp8_scaled_mm as _scaled_mm
from .fp8_scaled_mm import per_token_quant_fp8


def validate_fp8(device=None):
    if not callable(getattr(torch, "_scaled_mm", None)):
        raise RuntimeError("MUSA FP8 requires torch_musa with row-wise torch._scaled_mm support")


def fp8_quantize(x, qmax=448.0, eps=1e-12):
    """Preserve activation shape and return one FP32 scale per flattened token."""
    q, scale = per_token_quant_fp8(x.reshape(-1, x.shape[-1]), qmax=qmax, eps=eps)
    return q.view(x.shape), scale


def fp8_scaled_mm(a, b, scale_a, scale_b, out_dtype, bias=None):
    # DiT and Qwen already pass B[K, N]. Keep its column-major view without
    # copying the checkpoint's contiguous [N, K] storage on every invocation.
    if not a.shape[0] or not b.shape[1]:
        return a.new_empty((a.shape[0], b.shape[1]), dtype=out_dtype)
    if b.stride(0) != 1:
        b = b.t().contiguous().t()
    return _scaled_mm(a.contiguous(), b, scale_a, scale_b, out_dtype=out_dtype, bias=bias)


def fp8_linear(x, b, scale_b, bias=None, out_dtype=None):
    a, scale_a = fp8_quantize(x.reshape(-1, x.shape[-1]))
    y = fp8_scaled_mm(a, b, scale_a, scale_b, out_dtype or x.dtype, bias)
    return y.view(*x.shape[:-1], b.shape[1])
