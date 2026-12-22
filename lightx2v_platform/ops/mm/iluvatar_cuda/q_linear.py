"""
Iluvatar GPU quantized linear layers for text encoders (T5, CLIP, etc.)

These are nn.Module-based quantized linear layers optimized for Iluvatar GPU
"""

import torch
from torch import nn

from lightx2v_platform.ops.mm.iluvatar_cuda.fp8 import fp8_linear_iluvatar

try:
    import ixformer.inference.functions as ixf
except (ImportError, OSError):
    ixf = None


class IluvatarQuantLinearInt8(nn.Module):
    """
    Iluvatar GPU INT8 quantized linear layer for text encoders.

    Strategy:
        - Storage: INT8 - saves 50% memory
        - Computation: FP16 using PyTorch native ops
        - Dynamically dequantize INT8 → FP16 during forward pass

    Usage:
        Used in T5 text encoder when config has:
        {
            "t5_quantized": true,
            "t5_quant_scheme": "int8-iluvatar-cuda"
        }
    """

    def __init__(self, in_features, out_features, bias=True, dtype=torch.float16):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dtype = dtype
        assert ixf is not None, "iluvatar ixformer is not installed."
        # Register INT8 weight buffer
        self.register_buffer("weight", torch.empty((out_features, in_features), dtype=torch.int8))

        # Register FP32 scale buffer (per-channel)
        self.register_buffer("weight_scale", torch.empty((out_features, 1), dtype=torch.float32))

        # Register bias buffer
        if bias:
            self.register_buffer("bias", torch.empty(out_features, dtype=dtype))
        else:
            self.register_buffer("bias", None)

    def act_quant_func(self, x):
        x = x.contiguous()
        input_tensor_quant = torch.empty(x.shape, dtype=torch.int8, device=x.device)
        input_tensor_scale = torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device)
        ixf.dynamic_scaled_int8_quant(
            output=input_tensor_quant,
            input=x,
            scale=input_tensor_scale,
        )
        return input_tensor_quant, input_tensor_scale

    def forward(self, input_tensor):
        """
        Forward pass with INT8 → FP16 dequantization
        """
        # Handle T5-style input
        squeeze_output = False
        dtype = input_tensor.dtype
        if input_tensor.dim() == 3 and input_tensor.shape[0] == 1:
            input_tensor = input_tensor.squeeze(0)
            squeeze_output = True

        input_tensor_quant, input_tensor_scale = self.act_quant_func(input_tensor)
        output = ixf.w8a8(input=input_tensor_quant, weight=self.weight, i_scales=input_tensor_scale, w_scales=self.weight_scale.reshape(-1), bias=self.bias, out_dtype=dtype)

        if squeeze_output:
            output = output.unsqueeze(0)
        return output

    def _apply(self, fn):
        for module in self.children():
            module._apply(fn)

        def maybe_cast(t):
            if t is not None and t.device != fn(t).device:
                return fn(t)
            return t

        self.weight = maybe_cast(self.weight)
        self.weight_scale = maybe_cast(self.weight_scale)
        self.bias = maybe_cast(self.bias)

        return self

    def __repr__(self):
        return f"IluvatarQuantLinearInt8(in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, dtype={self.dtype})"


class IluvatarQuantLinearFp8(nn.Module):
    """Iluvatar TG300 FP8 linear layer for text encoders and video VAEs."""

    def __init__(self, in_features, out_features, bias=True, dtype=torch.float16):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dtype = dtype
        self.register_buffer("weight", torch.empty((out_features, in_features), dtype=torch.float8_e4m3fn))
        self.register_buffer("weight_scale", torch.empty((out_features, 1), dtype=torch.float32))
        if bias:
            self.register_buffer("bias", torch.empty(out_features, dtype=dtype))
        else:
            self.register_buffer("bias", None)

    def forward(self, input_tensor):
        output_dtype = input_tensor.dtype if input_tensor.dtype in (torch.bfloat16, torch.float16) else self.dtype
        return fp8_linear_iluvatar(
            input_tensor,
            self.weight,
            self.weight_scale,
            bias=self.bias,
            out_dtype=output_dtype,
        )

    def _apply(self, fn, recurse=True):
        if recurse:
            for module in self.children():
                module._apply(fn)

        def target_device(tensor):
            # Probe with an empty tensor so .to(dtype=...) never materializes a
            # converted copy of the full FP8 weight just to discard it.
            return fn(tensor.new_empty((0,))).device

        def move_preserving_dtype(tensor, dtype):
            if tensor is None:
                return None
            device = target_device(tensor)
            if device == tensor.device and tensor.dtype == dtype:
                return tensor
            return tensor.to(device=device, dtype=dtype)

        # FP8 weights and FP32 scales are storage formats, not compute dtypes;
        # Module.to(dtype=...) must move them without changing their dtypes.
        self.weight = move_preserving_dtype(self.weight, torch.float8_e4m3fn)
        self.weight_scale = move_preserving_dtype(self.weight_scale, torch.float32)
        # Bias is a regular compute tensor and should follow the requested
        # dtype/device just like nn.Linear's bias.
        self.bias = fn(self.bias) if self.bias is not None else None
        return self

    def __repr__(self):
        return f"IluvatarQuantLinearFp8(in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, dtype={self.dtype})"
