"""Iluvatar TG300 FP8 linear helpers backed by IxFormer."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from lightx2v_platform.base.iluvatar_cuda import ILUVATAR_ARCH_BI150, get_iluvatar_arch

ixf = None
_IXFORMER_IMPORT_ATTEMPTED = False
_IXFORMER_FP8_FUNCTIONS = (
    "fp8_per_token_dynamic_scaled",
    "fp8_per_channel_mm",
)


def _has_ixformer_fp8_functions(module) -> bool:
    return module is not None and all(callable(getattr(module, name, None)) for name in _IXFORMER_FP8_FUNCTIONS)


def _get_ixformer_functions():
    """Import IxFormer lazily so CPU fallback and non-Iluvatar hosts still work."""
    global ixf, _IXFORMER_IMPORT_ATTEMPTED
    if _has_ixformer_fp8_functions(ixf):
        return ixf
    if not _IXFORMER_IMPORT_ATTEMPTED:
        _IXFORMER_IMPORT_ATTEMPTED = True
        try:
            import ixformer.inference.functions as _ixf
        except (ImportError, OSError):
            _ixf = None
        ixf = _ixf
    return ixf if _has_ixformer_fp8_functions(ixf) else None


def _can_use_ixformer_fp8(input_tensor: torch.Tensor, weight: torch.Tensor) -> bool:
    if get_iluvatar_arch() == ILUVATAR_ARCH_BI150:
        return False
    return (
        input_tensor.device.type == "cuda"
        and input_tensor.device == weight.device
        and weight.dtype == torch.float8_e4m3fn
        and input_tensor.dtype in (torch.float16, torch.bfloat16)
        and input_tensor.ndim >= 1
        and weight.ndim == 2
        and weight.shape[-1] >= 64
        and weight.shape[-1] % 64 == 0
        and input_tensor.numel() > 0
    )


def _validate_linear_inputs(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
) -> None:
    if not torch.is_tensor(input_tensor):
        raise TypeError(f"input_tensor must be a torch.Tensor, got {type(input_tensor).__name__}")
    if not torch.is_tensor(weight):
        raise TypeError(f"weight must be a torch.Tensor, got {type(weight).__name__}")
    if not torch.is_tensor(weight_scale):
        raise TypeError(f"weight_scale must be a torch.Tensor, got {type(weight_scale).__name__}")
    if bias is not None and not torch.is_tensor(bias):
        raise TypeError(f"bias must be a torch.Tensor or None, got {type(bias).__name__}")
    if input_tensor.ndim < 1:
        raise ValueError(f"input_tensor must have at least one dimension, got {tuple(input_tensor.shape)}")
    if not input_tensor.is_floating_point():
        raise TypeError(f"input_tensor must have a floating-point dtype, got {input_tensor.dtype}")
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D [out_features, in_features], got {tuple(weight.shape)}")
    if weight.dtype != torch.float8_e4m3fn:
        raise TypeError(f"weight must have dtype torch.float8_e4m3fn, got {weight.dtype}")
    if input_tensor.shape[-1] != weight.shape[-1]:
        raise ValueError(f"input feature dimension {input_tensor.shape[-1]} does not match weight in_features {weight.shape[-1]}")
    if weight_scale.numel() != weight.shape[0]:
        raise ValueError(f"weight_scale must contain one value per output channel ({weight.shape[0]}), got shape {tuple(weight_scale.shape)}")
    if not weight_scale.is_floating_point():
        raise TypeError(f"weight_scale must have a floating-point dtype, got {weight_scale.dtype}")
    if bias is not None and (bias.ndim != 1 or bias.shape[0] != weight.shape[0]):
        raise ValueError(f"bias must have shape ({weight.shape[0]},), got {tuple(bias.shape)}")


def fp8_linear_iluvatar(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute a per-token FP8 x per-channel FP8 linear on Iluvatar GPUs.

    The IxFormer path uses dynamic per-token activation quantization and a
    per-channel scaled GEMM. Unsupported devices, dtypes, shapes, or a missing
    IxFormer installation fall back to a portable FP32 dequantized linear.
    """

    _validate_linear_inputs(input_tensor, weight, weight_scale, bias)
    output_dtype = out_dtype or input_tensor.dtype
    device = input_tensor.device
    if input_tensor.numel() == 0:
        return torch.empty((*input_tensor.shape[:-1], weight.shape[0]), dtype=output_dtype, device=device)

    # CPU pin buffers are intentionally kept around for block offload.  If a
    # caller invokes apply() without first moving its copy, align the operands
    # with the activation instead of failing in the kernel or F.linear.
    if weight.device != device:
        weight = weight.to(device=device)
    if weight_scale.device != device:
        weight_scale = weight_scale.to(device=device)
    if bias is not None and bias.device != device:
        bias = bias.to(device=device)

    ixf_functions = _get_ixformer_functions() if _can_use_ixformer_fp8(input_tensor, weight) else None
    if ixf_functions is not None:
        shape = input_tensor.shape
        x2d = input_tensor.reshape(-1, shape[-1]).contiguous()
        x_q, x_scale = ixf_functions.fp8_per_token_dynamic_scaled(x2d)
        kernel_weight = weight.contiguous()
        kernel_weight_scale = weight_scale.to(dtype=torch.float32).reshape(-1).contiguous()
        kernel_bias = bias.to(device=device, dtype=torch.bfloat16).contiguous() if bias is not None else None
        out = ixf_functions.fp8_per_channel_mm(
            x_q,
            kernel_weight,
            x_scale,
            kernel_weight_scale,
            bias=kernel_bias,
        )
        out = out.reshape(*shape[:-1], weight.shape[0])
        return out if out.dtype == output_dtype else out.to(output_dtype)

    dequant_weight = weight.to(torch.float32) * weight_scale.to(torch.float32).reshape(-1, 1)
    out = F.linear(
        input_tensor.to(torch.float32),
        dequant_weight,
        bias.to(torch.float32) if bias is not None else None,
    )
    return out if out.dtype == output_dtype else out.to(output_dtype)
