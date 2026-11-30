"""BF16 conditioning for layer normalization and scale/shift modulation."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _modulate(Normalized, Scale, Shift, Out, n, WIDTH: tl.constexpr, TILE: tl.constexpr):
    offsets = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = offsets < n
    normalized = tl.load(Normalized + offsets, mask=valid, other=0)
    scale = tl.load(Scale + offsets % WIDTH).to(tl.float32)
    shift = tl.load(Shift + offsets % WIDTH).to(tl.float32)
    factor = (1.0 + scale).to(tl.bfloat16).to(tl.float32)
    # The eager multiply rounds to FP32 before adding the shift.
    value = libdevice.add_rn(libdevice.mul_rn(normalized, factor), shift)
    tl.store(Out + offsets, value, mask=valid)


@triton.jit
def _prepare_backward(X, Grad, Scale, InputFP32, GradFP32, n, WIDTH: tl.constexpr, TILE: tl.constexpr):
    offsets = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = offsets < n
    x = tl.load(X + offsets, mask=valid, other=0).to(tl.float32)
    grad = tl.load(Grad + offsets, mask=valid, other=0).to(tl.float32)
    scale = tl.load(Scale + offsets % WIDTH).to(tl.float32)
    factor = (1.0 + scale).to(tl.bfloat16).to(tl.float32)
    tl.store(InputFP32 + offsets, x, mask=valid)
    tl.store(GradFP32 + offsets, grad * factor, mask=valid)


@triton.jit
def _affine_backward(Normalized, Scale, Grad, GradNormalized, GradScaleTerms, n, WIDTH: tl.constexpr, TILE: tl.constexpr):
    offsets = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = offsets < n
    normalized = tl.load(Normalized + offsets, mask=valid, other=0)
    grad = tl.load(Grad + offsets, mask=valid, other=0)
    scale = tl.load(Scale + offsets % WIDTH).to(tl.float32)
    factor = (1.0 + scale).to(tl.bfloat16).to(tl.float32)
    tl.store(GradNormalized + offsets, grad * factor, mask=valid)
    tl.store(GradScaleTerms + offsets, grad * normalized, mask=valid)


class TrainableAffine(torch.autograd.Function):
    """Modulate contiguous FP32 [1, tokens, width] by BF16 [1, 1, width] scale and shift."""

    @staticmethod
    def forward(ctx, normalized, scale, shift):
        output = torch.empty_like(normalized)
        grid = (triton.cdiv(output.numel(), 512),)
        _modulate[grid](normalized, scale, shift, output, output.numel(), output.size(-1), 512, enable_fp_fusion=False)
        ctx.save_for_backward(normalized, scale)
        return output

    @staticmethod
    def backward(ctx, grad):
        normalized, scale = ctx.saved_tensors
        grad_normalized, grad_scale_terms = normalized.new_empty((2, *normalized.shape)).unbind()
        grid = (triton.cdiv(normalized.numel(), 512),)
        _affine_backward[grid](normalized, scale, grad.contiguous(), grad_normalized, grad_scale_terms, normalized.numel(), normalized.size(-1), 512, enable_fp_fusion=False)
        # Keep the native FP32 reductions and their conversion to the conditioning dtype.
        grad_scale = grad_scale_terms.sum_to_size(scale.shape).to(scale.dtype)
        grad_shift = grad.sum_to_size(scale.shape).to(scale.dtype)
        return grad_normalized, grad_scale, grad_shift


class ModulatedLayerNorm(torch.autograd.Function):
    """Compute input gradients only. Callers must supply frozen scale and shift."""

    @staticmethod
    def forward(ctx, x, scale, shift, eps, output_dtype):
        # Keep native FP32 reductions and save the original BF16 input for backward.
        width = x.size(-1)
        normalized, mean, rstd = torch.ops.aten.native_layer_norm.default(x.float(), [width], None, None, eps)
        output = torch.empty_like(x, dtype=output_dtype)
        grid = (triton.cdiv(x.numel(), 512),)
        _modulate[grid](normalized, scale, shift, output, x.numel(), width, 512, enable_fp_fusion=False)
        ctx.save_for_backward(x, scale, mean, rstd)
        return output

    @staticmethod
    def backward(ctx, grad):
        x, scale, mean, rstd = ctx.saved_tensors
        width = x.size(-1)
        x_fp32, grad_fp32 = torch.empty((2, *x.shape), device=x.device, dtype=torch.float32).unbind()
        grid = (triton.cdiv(x.numel(), 512),)
        _prepare_backward[grid](x, grad.contiguous(), scale, x_fp32, grad_fp32, x.numel(), width, 512, enable_fp_fusion=False)
        dx, _, _ = torch.ops.aten.native_layer_norm_backward.default(grad_fp32, x_fp32, [width], mean, rstd, None, None, [True, False, False])
        return dx.to(x.dtype), None, None, None, None
