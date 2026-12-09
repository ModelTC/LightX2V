"""Shape/dtype bindings for existing registered LightX2V operators.

Preserve checkpoint precision independently of the global DTYPE setting.
"""

import torch
from torch import nn

from lightx2v.utils.registry_factory import (
    LN_WEIGHT_REGISTER,
    MM_WEIGHT_REGISTER,
)


class Linear(nn.Module):
    def __init__(self, weight, bias=None, native_requires_grad=False):
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("bias", bias)
        self._ops = {}
        self._unbiased_ops = {}
        self.native_requires_grad = native_requires_grad

    def forward(self, x):
        device_type = self.weight.device.type
        try:
            autocast_enabled = torch.is_autocast_enabled(device_type)
            dtype = torch.get_autocast_dtype(device_type) if autocast_enabled else self.weight.dtype
        except (RuntimeError, TypeError):
            dtype = self.weight.dtype
        if dtype not in self._ops:
            op = MM_WEIGHT_REGISTER["Default"]("weight", "bias" if self.bias is not None else None)
            tensors = {"weight": self.weight.to(dtype)}
            if self.bias is not None:
                tensors["bias"] = self.bias.to(dtype)
            op.load(tensors)
            self._ops[dtype] = op
        shape = x.shape[:-1]
        x = x.to(dtype)
        op = self._ops[dtype]
        # F.linear fuses bias for matrices and contiguous higher-rank inputs.
        # For strided higher-rank inputs it dispatches matmul then adds bias.
        # Flattening/copying those inputs changes both GEMM layout and BF16
        # rounding, so preserve that missing ranked-input path here.
        if x.ndim == 1 or (x.ndim != 2 and not x.is_contiguous()):
            # PyTorch's matmul folds a ranked input when its matrix operand
            # requires gradients, even inside no_grad/inference_mode. Preserve
            # this dispatch metadata without enabling gradients in LightX2V.
            # An autocast weight conversion under no_grad clears that flag.
            fold = self.native_requires_grad and dtype == self.weight.dtype and x.ndim > 2
            if fold:
                if dtype not in self._unbiased_ops:
                    plain = MM_WEIGHT_REGISTER["Default"]("weight")
                    plain.load({"weight": self.weight.to(dtype)})
                    self._unbiased_ops[dtype] = plain
                y = self._unbiased_ops[dtype].apply(x.reshape(-1, x.shape[-1])).reshape(*shape, self.weight.shape[0])
            else:
                y = torch.matmul(x, op.weight)
            if op.bias is not None:
                y = y + op.bias
            return y
        y = op.apply(x.reshape(-1, x.shape[-1]))
        return y.reshape(*shape, self.weight.shape[0])


class LayerNorm(nn.Module):
    def __init__(self, weight=None, bias=None, eps=1e-5):
        super().__init__()
        self.op = LN_WEIGHT_REGISTER["torch"]("weight" if weight is not None else None, "bias" if bias is not None else None, eps=eps)
        self.op.load({"weight": None if weight is None else weight.float(), "bias": None if bias is None else bias.float()})
        self.register_buffer("weight", self.op.weight)
        self.register_buffer("bias", self.op.bias)

    def forward(self, x):
        self.op.infer_dtype = torch.float32
        self.op.sensitive_layer_dtype = torch.float32
        with torch.autocast(x.device.type, enabled=False):
            return self.op.apply(x.float()).to(x.dtype)
