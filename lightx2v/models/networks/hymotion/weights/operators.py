"""Shape/dtype bindings for existing registered LightX2V operators.

Preserve checkpoint precision independently of the global DTYPE setting.
"""

import torch
from torch import nn

from lightx2v.utils.registry_factory import (
    LN_WEIGHT_REGISTER,
    MM_WEIGHT_REGISTER,
    RMS_WEIGHT_REGISTER,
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
        # Both text and motion projections are bound with BF16 weights.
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


class Norm(nn.Module):
    """Bind LayerNorm/RMSNorm while keeping normalization arithmetic in FP32."""

    def __init__(self, weight=None, bias=None, eps=1e-5, rms=False):
        super().__init__()
        if rms:
            self.op = RMS_WEIGHT_REGISTER["torch"]("weight", eps=eps)
        else:
            self.op = LN_WEIGHT_REGISTER["torch"]("weight" if weight is not None else None, "bias" if bias is not None else None, eps=eps)
        self.op.load({"weight": None if weight is None else weight.float(), "bias": None if bias is None else bias.float()})
        self.op.infer_dtype = self.op.sensitive_layer_dtype = torch.float32
        self.register_buffer("weight", self.op.weight)
        self.register_buffer("bias", None if rms else self.op.bias)

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            return self.op.apply(x.float()).to(x.dtype)


def bind_modules(module):
    """Bind BF16 matrix operators after loading.

    Normalization and non-matrix buffers (coordinates, frequencies, statistics)
    retain FP32. Callers own the boundaries around sampling and geometry.
    """

    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            child.bfloat16()
            op = Linear(child.weight.detach(), None if child.bias is None else child.bias.detach(), child.weight.requires_grad)
        elif isinstance(child, nn.LayerNorm):
            op = Norm(None if child.weight is None else child.weight.detach(), None if child.bias is None else child.bias.detach(), child.eps)
        elif isinstance(child, nn.RMSNorm):
            op = Norm(child.weight.detach(), eps=child.eps, rms=True)
        else:
            bind_modules(child)
            continue
        setattr(module, name, op)
