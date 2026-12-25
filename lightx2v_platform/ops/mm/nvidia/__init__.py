"""CUDA platform adapters. Load only the package required by the selected op."""

import torch

try:
    from magi_compiler import magi_register_custom_op
except ImportError:
    magi_register_custom_op = None


def cuda_gemm():
    from lightx2v_kernel_nvidia_cuda import gemm

    return gemm


def validate_fp8(device=None):
    from lightx2v_kernel_nvidia_triton import validate_fp8 as validate

    validate(device)


def fp8_quantize(x, qmax=448.0, eps=1e-12):
    from lightx2v_kernel_nvidia_triton import fp8_quantize as quantize

    return quantize(x, qmax=qmax, eps=eps)


def int8_quantize(x):
    from lightx2v_kernel_nvidia_triton import int8_quantize as quantize

    return quantize(x)


def fp8_scaled_mm(a, b, scale_a, scale_b, out_dtype, bias=None):
    from lightx2v_kernel_nvidia_triton import fp8_scaled_mm as scaled_mm

    return scaled_mm(a, b, scale_a, scale_b, out_dtype, bias)


def int8_scaled_mm(a, b, scale_a, scale_b, out_dtype, bias=None):
    from lightx2v_kernel_nvidia_triton import int8_scaled_mm as scaled_mm

    return scaled_mm(a, b, scale_a, scale_b, out_dtype, bias)


if magi_register_custom_op is not None:

    def _scaled_mm_meta(mat_a, mat_b, scales_a, scales_b, out_dtype, bias=None):
        return mat_a.new_empty((mat_a.shape[0], mat_b.shape[1]), dtype=out_dtype)

    @magi_register_custom_op("lightx2v::fp8_scaled_mm", infer_output_meta_fn=_scaled_mm_meta, is_subgraph_boundary=True)
    def _fp8_scaled_mm(
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        scales_a: torch.Tensor,
        scales_b: torch.Tensor,
        out_dtype: torch.dtype,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return fp8_scaled_mm(mat_a, mat_b, scales_a, scales_b, out_dtype, bias)


def fp8_linear(x, b, scale_b, bias=None, out_dtype=None):
    if magi_register_custom_op is not None:
        a, scale_a = fp8_quantize(x.reshape(-1, x.shape[-1]))
        y = torch.ops.lightx2v.fp8_scaled_mm(a, b, scale_a, scale_b, out_dtype or x.dtype, bias)
        return y.view(*x.shape[:-1], b.shape[1])
    from lightx2v_kernel_nvidia_triton import fp8_linear as linear

    return linear(x, b, scale_b, bias=bias, out_dtype=out_dtype)


def int8_linear(x, b, scale_b, bias=None, out_dtype=None):
    from lightx2v_kernel_nvidia_triton import int8_linear as linear

    return linear(x, b, scale_b, bias=bias, out_dtype=out_dtype)
