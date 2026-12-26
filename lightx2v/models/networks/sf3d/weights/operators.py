"""Shape/dtype bindings for existing registered LightX2V operators.

Preserve checkpoint precision independently of the global DTYPE setting.
"""

from functools import singledispatch

import torch
from torch import nn

from lightx2v.utils.registry_factory import (
    CONV2D_WEIGHT_REGISTER,
    LN_WEIGHT_REGISTER,
    MM_WEIGHT_REGISTER,
)


class Linear(nn.Module):
    def __init__(self, weight, bias=None, native_requires_grad=False):
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("bias", bias)
        self.native_requires_grad = native_requires_grad
        self.op = MM_WEIGHT_REGISTER["Default"]("weight", "bias" if bias is not None else None)
        self.op.load({"weight": weight, "bias": bias})
        self.unbiased = self.op
        if bias is not None and native_requires_grad:
            self.unbiased = MM_WEIGHT_REGISTER["Default"]("weight")
            self.unbiased.load({"weight": weight})

    def forward(self, x):
        shape = x.shape[:-1]
        x = x.to(self.weight.dtype)
        op = self.op
        if x.ndim == 1 or (x.ndim != 2 and not x.is_contiguous()):
            # F.linear folds strided batched inputs only for trainable matrices.
            if self.native_requires_grad and x.ndim > 2:
                y = self.unbiased.apply(x.reshape(-1, x.shape[-1])).reshape(*shape, self.weight.shape[0])
            else:
                y = torch.matmul(x, op.weight)
            if op.bias is not None:
                y = y + op.bias
            return y
        y = op.apply(x.reshape(-1, x.shape[-1]))
        return y.reshape(*shape, self.weight.shape[0])


class Conv2d(nn.Module):
    def __init__(self, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        super().__init__()
        self.op = CONV2D_WEIGHT_REGISTER["Default"]("weight", "bias" if bias is not None else None, stride=stride, padding=padding, dilation=dilation, groups=groups)
        self.op.load({"weight": weight, "bias": bias})
        self.register_buffer("weight", self.op.weight)
        self.register_buffer("bias", self.op.bias)

    def forward(self, x):
        return self.op.apply(x)


class LayerNorm(nn.Module):
    def __init__(self, weight=None, bias=None, eps=1e-5):
        super().__init__()
        self.op = LN_WEIGHT_REGISTER["torch"]("weight" if weight is not None else None, "bias" if bias is not None else None, eps=eps)
        self.op.infer_dtype = self.op.sensitive_layer_dtype = torch.float32
        self.op.load({"weight": None if weight is None else weight.float(), "bias": None if bias is None else bias.float()})
        self.register_buffer("weight", self.op.weight)
        self.register_buffer("bias", self.op.bias)

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            return self.op.apply(x.float()).to(x.dtype)


@singledispatch
def bind_modules(module):
    """Bind the checkpoint's feature and decoder layers at their loaded precision."""
    for name, child in module.named_children():
        setattr(module, name, bind_modules(child))
    return module


@bind_modules.register
def _bind_linear(module: nn.Linear):
    return Linear(module.weight.detach(), None if module.bias is None else module.bias.detach(), module.weight.requires_grad)


@bind_modules.register
def _bind_conv(module: nn.Conv2d):
    if module.padding_mode != "zeros":
        raise ValueError("SF3D convolutions require zero padding")
    bias = None if module.bias is None else module.bias.detach()
    return Conv2d(module.weight.detach(), bias, module.stride, module.padding, module.dilation, module.groups)


@bind_modules.register
def _bind_norm(module: nn.LayerNorm):
    weight = None if module.weight is None else module.weight.detach()
    bias = None if module.bias is None else module.bias.detach()
    return LayerNorm(weight, bias, module.eps)
