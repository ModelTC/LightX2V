"""Public NVIDIA W8A8 API. B is the logical [K, N] transposed weight view."""

import math
from typing import Optional

import torch

from .. import hardware
from .dispatch import _CAN_BIND, _linear_plans, _put, _quant_plans, launch_mm, launch_q, mm_config, quant_config


def _quant(x, integer, qmax, eps, *, plan=None):
    # A hit is an already validated 2-D input signature, never an input
    # tensor. Rebinding launches on the current stream, even during capture.
    if _CAN_BIND and x.is_cuda and x.ndim == 2 and x.stride(1) == 1 and x.device.index == torch.cuda.current_device():
        key = (x.device, x.dtype, x.shape, x.stride(0), x.data_ptr() % 16, integer, qmax, eps)
        entry = _quant_plans.get(key)
        if entry is not None:
            run, args = entry
            q = torch.empty_like(x, dtype=torch.int8 if integer else torch.float8_e4m3fn, memory_format=torch.contiguous_format)
            s = x.new_empty((x.shape[0], 1), dtype=torch.float32)
            run(x, q, s, *args)
            if plan is not None:
                plan.append(entry)
            return q, s
    else:
        key = None
    if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Quant requires a CUDA FP16, BF16 or FP32 tensor")
    if not integer:
        hardware.validate_fp8(x.device)
    if not 0 < qmax <= 448 or not math.isfinite(eps) or eps <= 0:
        raise ValueError("Invalid quantization range")
    if not x.ndim or x.shape[-1] == 0:
        raise ValueError("Quant requires a nonempty last dimension")
    k = x.shape[-1]
    matrix = x if x.ndim == 2 else x.reshape(-1, k)
    if matrix.stride(-1) != 1:
        matrix = matrix.contiguous()
    q = torch.empty(matrix.shape, dtype=torch.int8 if integer else torch.float8_e4m3fn, device=x.device)
    s = torch.empty((matrix.shape[0], 1), dtype=torch.float32, device=x.device)
    if matrix.shape[0]:
        config = quant_config(matrix, integer, qmax, eps)
        with torch.cuda.device(x.device):
            bound = launch_q(matrix, q, s, qmax, eps, config)
        if key is not None:
            _put(_quant_plans, key, bound)
            if plan is not None:
                plan.append(bound)
    return (q if x.ndim == 2 else q.view(x.shape)), s


def _mm(a, b, sa, sb, out_dtype, bias, integer, *, plan=None):
    if not a.is_cuda or a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("Expected CUDA matrices A[M,K] and B[K,N]")
    if not integer:
        hardware.validate_fp8(a.device)
    if a.dtype != b.dtype or a.dtype != (torch.int8 if integer else torch.float8_e4m3fn):
        raise TypeError("A and B must both use the selected 8-bit format")
    if out_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError("Output must be BF16, FP16 or FP32")
    m, k = a.shape
    n = b.shape[1]
    if sa.numel() != m or sb.numel() != n or (bias is not None and bias.numel() != n):
        raise ValueError("Expected one scale per row / output channel and optional bias[N]")
    if not (a.device == b.device == sa.device == sb.device and (bias is None or bias.device == a.device)):
        raise ValueError("All operands must reside on the same device")
    if integer and k > 131071:
        raise ValueError("Reduction length exceeds safe signed INT8 x INT8 to INT32 range")
    if not k:
        raise ValueError("Empty reduction dimension")
    y = torch.empty((m, n), dtype=out_dtype, device=a.device)
    if m and n:
        config = mm_config(a, b, bias, out_dtype)
        sa, sb = sa.float().contiguous(), sb.float().contiguous()
        bias = None if bias is None else bias.contiguous()
        with torch.cuda.device(a.device):
            bound = launch_mm(a, b, sa, sb, bias, y, config, standalone=plan is None)
        if plan is not None and bound is not None:
            plan.append(bound)
    return y


# Keep descriptors and hardware queries outside Dynamo tracing. Direct calls
# avoid custom_op dispatcher overhead on the eager inference hot path.
@torch.library.custom_op("lxv_triton::quant", mutates_args=(), device_types="cuda")
def _quant_op(x: torch.Tensor, integer: bool, qmax: float, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    return _quant(x, integer, qmax, eps)


@_quant_op.register_fake
def _quant_fake(x, integer, qmax, eps):
    return (
        x.new_empty(x.shape, dtype=torch.int8 if integer else torch.float8_e4m3fn),
        x.new_empty((x.numel() // x.shape[-1], 1), dtype=torch.float32),
    )


@torch.library.custom_op("lxv_triton::scaled_mm", mutates_args=(), device_types="cuda")
def _mm_op(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    out_dtype: torch.dtype,
    bias: Optional[torch.Tensor],
    integer: bool,
) -> torch.Tensor:
    return _mm(a, b, sa, sb, out_dtype, bias, integer)


@_mm_op.register_fake
def _mm_fake(a, b, sa, sb, out_dtype, bias, integer):
    return a.new_empty((a.shape[0], b.shape[1]), dtype=out_dtype)


def fp8_quantize(x, qmax=448.0, eps=1e-12):
    op = _quant_op if torch.compiler.is_compiling() else _quant
    return op(x, False, float(qmax), float(eps))


def int8_quantize(x):
    op = _quant_op if torch.compiler.is_compiling() else _quant
    return op(x, True, 127.0, 1e-10)


def fp8_scaled_mm(a, b, scale_a, scale_b, out_dtype, bias=None):
    op = _mm_op if torch.compiler.is_compiling() else _mm
    return op(a, b, scale_a, scale_b, out_dtype, bias, False)


def int8_scaled_mm(a, b, scale_a, scale_b, out_dtype, bias=None):
    op = _mm_op if torch.compiler.is_compiling() else _mm
    return op(a, b, scale_a, scale_b, out_dtype, bias, True)


def _dense_linear(x, b, sb, dt, integer):
    """Reuse compiled launches for dense projections on the current stream."""
    m, k = x.shape
    n = b.shape[1]
    key = (x.device, x.dtype, b.dtype, dt, integer, m, n, k)
    pair = _linear_plans.get(key)
    if pair is None:
        # The caller has already checked the dense layout, scales and device.
        # Bind each slice on its first execution, without a second full GEMM.
        if (
            not integer
            and x.dtype == dt == torch.bfloat16
            and b.dtype == torch.float8_e4m3fn
            and hardware.get_device_info(x.device)[0] == 120
        ):
            from .gemm.sm120 import prepare_pipeline

            pipeline = prepare_pipeline(x, b, sb)
            if pipeline is not None:
                run, y = pipeline
                _put(_linear_plans, key, run)
                return y

        plan = []
        q, s = _quant(x, True, 127.0, 1e-10, plan=plan) if integer else _quant(x, False, 448.0, 1e-12, plan=plan)
        y = _mm(q, b, s, sb, dt, None, integer, plan=plan)
        if len(plan) == 2:
            _put(_linear_plans, key, tuple(plan))
        return y
    if callable(pair):
        return pair(x, b, sb)
    (quant, qargs), mm = pair
    q = x.new_empty((m, k), dtype=b.dtype)
    s = x.new_empty((m, 1), dtype=torch.float32)
    y = x.new_empty((m, n), dtype=dt)
    # Descriptors are local to this call. Cached functions only hold scalar
    # arguments and compiled code. Always bind the caller's tensors and stream.
    if mm.descriptor is None:
        a_desc, b_desc = q, b
    else:
        a_desc = mm.descriptor(q, (m, k), (k, 1), *mm.a_spec)
        b_desc = mm.descriptor(b, (n, k), (k, 1), *mm.b_spec)
    quant(x, q, s, *qargs)
    if mm.has_bias_slot:
        mm.run(a_desc, b_desc, s, sb, None, y, *mm.args)
    else:
        mm.run(a_desc, b_desc, s, sb, y, *mm.args)
    return y


def _linear(x, b, sb, bias, out_dtype, integer):
    dt = out_dtype or x.dtype
    if (
        _CAN_BIND
        and not torch.compiler.is_compiling()
        and bias is None
        and x.is_cuda
        and x.ndim == b.ndim == 2
        and x.size(1) % 16 == 0
        and x.size(1) == b.size(0)
        and sb.numel() == b.size(1)
        and x.device == b.device == sb.device
        and x.device.index == torch.cuda.current_device()
        and x.stride() == (x.size(1), 1)
        and b.stride() == (1, x.size(1))
        and sb.is_contiguous()
        and sb.dtype == torch.float32
        and (x.data_ptr() | b.data_ptr() | sb.data_ptr()) % 16 == 0
    ):
        return _dense_linear(x, b, sb, dt, integer)
    quant, mm = (int8_quantize, int8_scaled_mm) if integer else (fp8_quantize, fp8_scaled_mm)
    q, s = quant(x)
    if x.ndim == 2:
        return mm(q, b, s, sb, dt, bias)
    return mm(q.reshape(-1, q.shape[-1]), b, s, sb, dt, bias).view(*x.shape[:-1], b.shape[1])


@torch.library.custom_op("lxv_triton::short_fp8_linear", mutates_args=(), device_types="cuda")
def _short_fp8_linear(x: torch.Tensor, b: torch.Tensor, sb: torch.Tensor) -> torch.Tensor:
    return _linear(x, b, sb, None, x.dtype, False)


@_short_fp8_linear.register_fake
def _short_fp8_linear_fake(x, b, sb):
    return x.new_empty((x.shape[0], b.shape[1]))


def fp8_linear(x, b, scale_b, bias=None, out_dtype=None):
    # A single graph boundary lets short projections reuse both launchers.
    # Dynamo folds the device properties at trace time.
    if _CAN_BIND and torch.compiler.is_compiling() and x.is_cuda and x.ndim == 2 and bias is None and out_dtype in (None, x.dtype):
        props = torch.cuda.get_device_properties(x.device)
        if (props.major, props.minor) == (9, 0) and x.shape[0] <= 512:
            return _short_fp8_linear(x, b, scale_b)
    if x.ndim > 2 and x.is_cuda and x.is_contiguous() and x.shape[-1] and not torch.compiler.is_compiling():
        if hardware.get_device_info(x.device)[0] == 120:
            y = _linear(x.view(-1, x.shape[-1]), b, scale_b, bias, out_dtype, False)
            return y.view(*x.shape[:-1], b.shape[1])
    return _linear(x, b, scale_b, bias, out_dtype, False)


def int8_linear(x, b, scale_b, bias=None, out_dtype=None):
    return _linear(x, b, scale_b, bias, out_dtype, True)
