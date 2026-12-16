"""Cambricon training operators for the image model adapters."""

from functools import lru_cache
from types import MethodType

import torch
import torch.nn.functional as F
from diffusers.models.normalization import RMSNorm


def modulated_layer_norm(states, scale, shift, eps):
    weight = (1 + scale[0]).float()
    return F.layer_norm(states.float(), (states.size(-1),), weight, shift[0].float(), eps)


def adaptive_norm(norm, states, scale, shift):
    # With one image, per-sample modulation is an ordinary affine LayerNorm.
    if (
        type(norm) is torch.nn.LayerNorm
        and norm.weight is None
        and norm.bias is None
        and states.ndim == 3
        and states.size(0) == 1
        and norm.normalized_shape == (states.size(-1),)
        and scale.shape == shift.shape == (1, states.size(-1))
        and not (scale.requires_grad or shift.requires_grad)
        and states.device.type == "mlu"
        and torch.is_autocast_enabled("mlu")
        and torch.get_autocast_dtype("mlu") == torch.bfloat16
        and states.dtype == scale.dtype == shift.dtype == torch.bfloat16
        and not (norm._forward_hooks or norm._forward_pre_hooks or norm._backward_hooks or norm._backward_pre_hooks)
    ):
        return modulated_layer_norm(states, scale, shift, norm.eps)
    return norm(states) * (1 + scale[:, None]) + shift[:, None]


def _weighted_rms_norm(states, weight, eps):
    inv = torch.rsqrt(states.float().square().mean(-1, keepdim=True) + eps)
    return (states * inv).to(weight.dtype) * weight


@lru_cache(maxsize=1)
def _compiled_rms_norm():
    # Inductor uses the current torch-mlu backend. Preserve the BF16 casts in
    # both the forward expression and the two paths contributing to dX.
    return torch.compile(_weighted_rms_norm, fullgraph=True, dynamic=True, options={"emulate_precision_casts": True})


def mlu_rms_norm(norm, states):
    if norm.training and states.device.type == "mlu" and states.dtype == norm.weight.dtype == torch.bfloat16 and not norm.weight.requires_grad:
        return _compiled_rms_norm()(states, norm.weight, norm.eps)
    return RMSNorm.forward(norm, states)


def enable_rms_norm(blocks):
    for block in blocks:
        for norm in block.modules():
            if type(norm) is RMSNorm and norm.weight is not None and norm.bias is None and "forward" not in vars(norm):
                norm.forward = MethodType(mlu_rms_norm, norm)
