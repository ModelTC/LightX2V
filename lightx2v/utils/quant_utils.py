import torch


class BaseQuantizer:
    """Calibrate a tensor, its last-axis rows, or contiguous groups of values."""

    def __init__(self, bit, symmetric, granularity, **kwargs):
        self.bit = bit
        self.sym = symmetric
        self.granularity = granularity
        self.kwargs = kwargs
        if self.granularity == "per_group":
            self.group_size = self.kwargs["group_size"]
        self.calib_algo = self.kwargs.get("calib_algo", "minmax")

    def get_tensor_range(self, tensor):
        if self.calib_algo == "minmax":
            return self.get_minmax_range(tensor)
        if self.calib_algo == "mse":
            return self.get_mse_range(tensor)
        raise ValueError(f"Unsupported calibration algorithm: {self.calib_algo}")

    def get_minmax_range(self, tensor):
        if self.granularity == "per_tensor":
            return tensor.min(), tensor.max()
        return tensor.amin(dim=-1, keepdim=True), tensor.amax(dim=-1, keepdim=True)

    def get_mse_range(self, tensor):
        raise NotImplementedError

    def get_qparams(self, tensor_range, device):
        minimum, maximum = tensor_range
        qmin, qmax = self.qmin.to(device), self.qmax.to(device)
        if self.sym:
            abs_max = torch.maximum(maximum.abs(), minimum.abs())
            scales = abs_max.clamp_min(1e-5) / qmax
            zeros = scales.new_zeros(())
        else:
            # The zero point must represent zero even for one-sided ranges.
            minimum = minimum.clamp_max(0)
            maximum = maximum.clamp_min(0)
            scales = (maximum - minimum).clamp_min(1e-5) / (qmax - qmin)
            zeros = (qmin - torch.round(minimum / scales)).clamp(qmin, qmax)
        return scales, zeros, qmax, qmin

    def reshape_tensor(self, tensor):
        if self.granularity == "per_group":
            return tensor.reshape(-1, self.group_size)
        return tensor

    def restore_tensor(self, tensor, shape):
        return tensor.reshape(shape)

    def get_tensor_qparams(self, tensor):
        # Compute ranges, scales and division in FP32 to avoid FP16 overflow and underflow.
        if tensor.dtype == torch.float16:
            tensor = tensor.float()
        grouped = self.reshape_tensor(tensor)
        tensor_range = self.get_tensor_range(grouped)
        scales, zeros, qmax, qmin = self.get_qparams(tensor_range, grouped.device)
        return grouped, scales, zeros, qmax, qmin

    def fake_quant_tensor(self, tensor):
        grouped, scales, zeros, qmax, qmin = self.get_tensor_qparams(tensor)
        result = self.quant_dequant(grouped, scales, zeros, qmax, qmin)
        if tensor.dtype == torch.float16 and not self.sym:
            # Rounding the zero point can move a dequantized endpoint outside FP16.
            bounds = torch.finfo(tensor.dtype)
            result = result.clamp(bounds.min, bounds.max)
        return self.restore_tensor(result, tensor.shape).to(tensor.dtype)

    def real_quant_tensor(self, tensor):
        """Return unpacked quantized values, scales and an optional zero point."""
        grouped, scales, zeros, qmax, qmin = self.get_tensor_qparams(tensor)
        result = self.quant(grouped, scales, zeros, qmax, qmin)
        return self.restore_tensor(result, tensor.shape), scales, None if self.sym else zeros


class IntegerQuantizer(BaseQuantizer):
    def __init__(self, bit, symmetric, granularity, **kwargs):
        super().__init__(bit, symmetric, granularity, **kwargs)
        self.dst_nbins = 2**self.bit
        if "int_range" in self.kwargs:
            qmin, qmax = self.kwargs["int_range"]
        elif self.sym:
            half_range = self.dst_nbins // 2
            qmin, qmax = -half_range, half_range - 1
        else:
            qmin, qmax = 0.0, self.dst_nbins - 1
        self.qmin, self.qmax = torch.tensor(qmin), torch.tensor(qmax)

    def quant(self, tensor, scales, zeros, qmax, qmin):
        return (torch.round(tensor / scales) + zeros).clamp_(qmin, qmax)

    def dequant(self, tensor, scales, zeros):
        values = self.reshape_tensor(tensor)
        if zeros is not None:
            values = values - zeros
        return self.restore_tensor(values * scales, tensor.shape)

    def quant_dequant(self, tensor, scales, zeros, qmax, qmin):
        quantized = self.quant(tensor, scales, zeros, qmax, qmin)
        return self.dequant(quantized, scales, zeros)


class FloatQuantizer(BaseQuantizer):
    def __init__(self, bit, symmetric, granularity, **kwargs):
        super().__init__(bit, symmetric, granularity, **kwargs)
        if not self.sym:
            raise ValueError("Floating-point quantization requires symmetric scaling")
        if self.bit == "e4m3":
            self.e_bits, self.m_bits, self.fp_dtype = 4, 3, torch.float8_e4m3fn
        elif self.bit == "e5m2":
            self.e_bits, self.m_bits, self.fp_dtype = 5, 2, torch.float8_e5m2
        else:
            raise ValueError(f"Unsupported bit configuration: {self.bit}")
        bounds = torch.finfo(self.fp_dtype)
        self.qmin, self.qmax = torch.tensor(bounds.min), torch.tensor(bounds.max)

    def quant(self, tensor, scales, zeros, qmax, qmin):
        # qtorch builds an extension on import. Keep it off the startup path.
        from qtorch.quant import float_quantize

        scaled = (tensor / scales).clamp_(qmin, qmax)
        # qtorch launches its CUDA kernel on the current device.
        with torch.cuda.device_of(scaled):
            return float_quantize(scaled.float(), self.e_bits, self.m_bits, rounding="nearest")

    def dequant(self, tensor, scales, out_dtype=torch.bfloat16):
        values = self.reshape_tensor(tensor).float()
        result = values * scales.to(device=tensor.device, dtype=torch.float32)
        return self.restore_tensor(result, tensor.shape).to(out_dtype)

    def quant_dequant(self, tensor, scales, zeros, qmax, qmin):
        quantized = self.quant(tensor, scales, zeros, qmax, qmin)
        return self.dequant(quantized, scales, out_dtype=tensor.dtype)


def quantize_weight_per_channel(weight: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel quantization with FP32 scales."""
    if dtype == torch.int8:
        quantizer = IntegerQuantizer(8, True, "per_channel")
    elif dtype == torch.float8_e4m3fn:
        quantizer = FloatQuantizer("e4m3", True, "per_channel")
    else:
        raise ValueError(f"Unsupported weight dtype: {dtype}")

    quantized, scales, _ = quantizer.real_quant_tensor(weight.float())
    return quantized.to(dtype), scales


def quant_fp8_vllm(input_tensor):
    from vllm import _custom_ops as ops

    return ops.scaled_fp8_quant(input_tensor, scale=None, scale_ub=None, use_per_token_if_dynamic=True)


def dequant_fp8_vllm(input_tensor_fp8, input_tensor_scale, dtype):
    return input_tensor_fp8.to(dtype) * input_tensor_scale.to(dtype)
