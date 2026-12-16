"""MetaX BF16 RMSNorm with FP32 accumulation of the trainable weight gradient."""

from types import MethodType

import torch


class _RMSNormWeightGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        output, inv_rms = torch.ops.aten._fused_rms_norm.default(x, [weight.numel()], weight, eps)
        ctx.save_for_backward(x, weight, inv_rms)
        ctx.eps = eps
        return output

    @staticmethod
    def backward(ctx, grad):
        x, weight, inv_rms = ctx.saved_tensors
        grad_x, _ = torch.ops.aten._fused_rms_norm_backward.default(grad, x, [weight.numel()], inv_rms, weight, [True, False])
        # C500 native backward can return zero weight gradients on the 512-token text stream.
        value = x.float()
        normalized = value * (value.square().mean(dim=-1, keepdim=True) + ctx.eps).rsqrt()
        grad_weight = (normalized * grad.float()).sum(dim=tuple(range(x.ndim - 1))).to(weight.dtype)
        return grad_x, grad_weight, None


def _forward(module, x):
    if module.training and x.is_cuda and module.weight.requires_grad and x.dtype == module.weight.dtype == torch.bfloat16:
        return _RMSNormWeightGrad.apply(x, module.weight, module.eps)
    return torch.nn.RMSNorm.forward(module, x)


def enable_text_qk_fp32_weight_grad(blocks):
    """Correct the affine weight gradients of the double-stream text Q/K norms."""
    for block in blocks:
        for norm in (block.attn.norm_added_q, block.attn.norm_added_k):
            if type(norm) is not torch.nn.RMSNorm or norm.weight is None or len(norm.normalized_shape) != 1 or norm.eps is None:
                raise ValueError("FP32 text Q/K weight gradients require affine RMSNorm with one feature dimension and explicit eps")
            norm.forward = MethodType(_forward, norm)
