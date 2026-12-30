from collections.abc import MutableMapping

import torch

from lightx2v_platform.base.global_var import AI_DEVICE
from lightx2v_platform.ops.mm.template import MMWeightPerChannelQuantTemplate, MMWeightQuantTemplate
from lightx2v_platform.registry_factory import PLATFORM_MM_WEIGHT_REGISTER

try:
    import torch_npu
except ImportError:
    torch_npu = None


@PLATFORM_MM_WEIGHT_REGISTER("int8-npu")
class MMWeightWint8channelAint8channeldynamicNpu(MMWeightPerChannelQuantTemplate):
    """
    Name: W-int8-channel-sym-A-int8-channel-sym-dynamic-Npu

    Quant MM:
        Weight: int8 perchannel sym
        Act: int8 perchannel dynamic sym
        Kernel: npu
    """

    checkpoint_dtype = torch.int8

    def __init__(
        self,
        weight_name,
        bias_name,
        create_cuda_buffer=False,
        create_cpu_buffer=False,
        lazy_load=False,
        lazy_load_file=None,
        is_post_adapter=False,
        lora_prefix="diffusion_model.blocks",
        lora_path="",
    ):
        super().__init__(weight_name, bias_name, create_cuda_buffer, create_cpu_buffer, lazy_load, lazy_load_file, is_post_adapter, lora_prefix, lora_path)
        self.load_func = self.load_int8_perchannel_sym
        self.weight_need_transpose = True
        self.act_quant_func = self.act_quant_int8_perchannel_sym_npu

    def act_quant_int8_perchannel_sym_npu(self, x):
        input_tensor_quant, input_tensor_scale = torch_npu.npu_dynamic_quant(x)
        return input_tensor_quant, input_tensor_scale

    def apply(self, input_tensor):
        dtype = input_tensor.dtype
        input_tensor_quant, input_tensor_scale = self.act_quant_func(input_tensor)
        output_tensor = torch_npu.npu_quant_matmul(
            input_tensor_quant, self.weight, self.weight_scale.reshape(-1), offset=None, bias=self.bias, pertoken_scale=input_tensor_scale.reshape(-1), output_dtype=dtype
        )
        return output_tensor


@PLATFORM_MM_WEIGHT_REGISTER("mxfp8-npu")
class MMWeightWmxfp8Amxfp8dynamicNpu(MMWeightQuantTemplate):
    """Online W8A8 MXFP8 for Ascend NPU using group-32 E8M0 scales.

    Block CPU offload support: offloaded CPU blocks and their device slots store
    the quantized FP8 weight (``[K, N]``) and E8M0 scale (``[ceil(K/64), N, 2]``
    uint8) so prefetch only copies quantized tensors. The CPU block quantizes
    its BF16/FP16 checkpoint tensor once during loading; device slots are
    populated through the standard template ``load_state_dict`` copy path.
    """

    @staticmethod
    def validate_runtime():
        """Check the required TorchNPU interfaces before loading the checkpoint."""
        if AI_DEVICE != "npu":
            raise RuntimeError("mxfp8-npu requires an Ascend NPU device")
        required = ("npu_dynamic_mx_quant", "npu_quant_matmul", "float8_e8m0fnu")
        if torch_npu is None or not all(hasattr(torch_npu, name) for name in required):
            raise RuntimeError("mxfp8-npu requires TorchNPU with MXFP8 quantization, matmul and E8M0 support")

    @staticmethod
    def _pinned_copy(tensor: torch.Tensor) -> torch.Tensor:
        """Copy a tensor to pinned CPU memory (falls back to plain CPU on failure)."""
        try:
            host = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
        except Exception:
            host = torch.empty(tensor.shape, dtype=tensor.dtype)
        host.copy_(tensor)
        return host

    def _quantize_checkpoint_weight(self, weight: torch.Tensor):
        """Quantize a 2D checkpoint weight ``[N, K]`` to final inference layout."""
        if weight.dim() != 2:
            raise ValueError(f"mxfp8-npu expects a 2D weight, got {tuple(weight.shape)} for {self.weight_name}")
        if weight.dtype not in (torch.bfloat16, torch.float16):
            raise TypeError(f"mxfp8-npu expects BF16/FP16 weights, got {weight.dtype} for {self.weight_name}")
        if weight.shape[1] % 32 != 0:
            raise ValueError(f"mxfp8-npu requires the K dimension to be divisible by 32 for {self.weight_name}")
        weight_dev = weight.to(AI_DEVICE).contiguous()
        weight_fp8, weight_scale = torch_npu.npu_dynamic_mx_quant(weight_dev, dst_type=torch.float8_e4m3fn)
        del weight_dev
        # TorchNPU returns padded scale pairs with shape [N, ceil(K / 64), 2].
        weight_fp8 = weight_fp8.transpose(0, 1).contiguous()
        weight_scale = weight_scale.transpose(0, 1).contiguous()
        return weight_fp8, weight_scale

    def _drop_source(self, weight_dict) -> None:
        for name in (self.weight_name, self.bias_name):
            if name is not None and name in weight_dict:
                del weight_dict[name]

    # ------------------------------------------------------------------
    # Offline MXFP8 weights (pre-quantized msModelSlim checkpoint leaves)
    # ------------------------------------------------------------------
    def _get_offline_inputs(self, weight_dict):
        weight = weight_dict[self.weight_name]
        scale_key = self.weight_name + "_scale"
        scale = weight_dict.get(scale_key)
        if scale is None:
            raise KeyError(f"offline mxfp8-npu requires {scale_key!r} alongside {self.weight_name!r}")
        return weight, scale

    @staticmethod
    def _offline_runtime_layout(weight: torch.Tensor, scale: torch.Tensor, weight_name: str):
        """Convert offline ``[N, K]`` fp8 weight + ``[N, K/32]`` E8M0 scale to runtime layout."""
        if weight.dtype != torch.float8_e4m3fn:
            raise TypeError(f"offline mxfp8-npu expects float8_e4m3fn weight, got {weight.dtype} for {weight_name}")
        if weight.dim() != 2:
            raise ValueError(f"offline mxfp8-npu expects a 2D weight, got {tuple(weight.shape)} for {weight_name}")
        n, k = weight.shape
        if k % 64 != 0:
            raise ValueError(f"offline mxfp8-npu requires K divisible by 64 for {weight_name}, got {k}")
        if scale.dim() != 2 or tuple(scale.shape) != (n, k // 32):
            raise ValueError(f"offline mxfp8-npu expects weight_scale shape {(n, k // 32)} for {weight_name}, got {tuple(scale.shape)}")
        if scale.dtype == torch.uint8:
            s_u8 = scale
        elif getattr(torch, "float8_e8m0fnu", None) is not None and scale.dtype == torch.float8_e8m0fnu:
            s_u8 = scale.view(torch.uint8)
        else:
            raise TypeError(f"offline mxfp8-npu expects uint8/E8M0 weight_scale, got {scale.dtype} for {weight_name}")
        # weight: [N, K] -> [K, N]; scale: [N, K/32] -> [N, K/64, 2] -> [K/64, N, 2] (pairs of E8M0 bytes).
        weight_t = weight.transpose(0, 1).contiguous()
        scale_t = s_u8.reshape(n, k // 64, 2).transpose(0, 1).contiguous()
        return weight_t, scale_t

    def _drop_offline_source(self, weight_dict) -> None:
        for name in (self.weight_name, self.bias_name, self.weight_name + "_scale" if self.weight_name else None):
            if name is not None and name in weight_dict:
                del weight_dict[name]

    def _load_offline_pinned_cpu(self, weight_dict) -> None:
        """Offloaded CPU block: keep pre-quantized FP8 tensors in (pinned) host memory."""
        weight, scale = self._get_offline_inputs(weight_dict)
        if weight.device.type != "cpu":
            weight = weight.cpu()
        if scale.device.type != "cpu":
            scale = scale.cpu()
        weight_t, scale_t = self._offline_runtime_layout(weight, scale, self.weight_name)
        pin_weight = self._pinned_copy(weight_t)
        pin_weight_scale = self._pinned_copy(scale_t)
        del weight_t, scale_t
        pin_bias = None
        if self.bias_name is not None:
            bias = weight_dict[self.bias_name].to(torch.float32)
            pin_bias = self._pinned_copy(bias)
            del bias
        self.weight = None
        self.weight_scale = None
        self.bias = None
        self.pin_weight = pin_weight
        self.pin_weight_scale = pin_weight_scale
        self.pin_bias = pin_bias
        self._drop_offline_source(weight_dict)

    def _load_offline_device_buffers(self, weight_dict) -> None:
        """Device slot (create_cuda_buffer=True): allocate FP8 buffers from offline tensors."""
        weight, scale = self._get_offline_inputs(weight_dict)
        if weight.device.type != "cpu":
            weight = weight.cpu()
        if scale.device.type != "cpu":
            scale = scale.cpu()
        weight_t, scale_t = self._offline_runtime_layout(weight, scale, self.weight_name)
        self.weight_cuda_buffer = weight_t.to(AI_DEVICE)
        self.weight_scale_cuda_buffer = scale_t.to(AI_DEVICE)
        self.weight = self.weight_cuda_buffer
        self.weight_scale = self.weight_scale_cuda_buffer
        if self.bias_name is not None:
            self.bias_cuda_buffer = weight_dict[self.bias_name].to(AI_DEVICE, dtype=torch.float32)
            self.bias = self.bias_cuda_buffer
        else:
            self.bias_cuda_buffer = None
            self.bias = None

    def _load_offline_device(self, weight_dict) -> None:
        """Resident / non-offload block from offline pre-quantized tensors."""
        weight, scale = self._get_offline_inputs(weight_dict)
        if weight.device.type != "cpu":
            weight = weight.cpu()
        if scale.device.type != "cpu":
            scale = scale.cpu()
        weight_t, scale_t = self._offline_runtime_layout(weight, scale, self.weight_name)
        self.weight = weight_t.to(AI_DEVICE)
        self.weight_scale = scale_t.to(AI_DEVICE)
        self.bias = weight_dict[self.bias_name].to(AI_DEVICE, dtype=torch.float32) if self.bias_name is not None else None
        self._drop_offline_source(weight_dict)

    def _load_pinned_cpu(self, weight_dict) -> None:
        """Offloaded CPU block: quantize once and keep FP8 tensors in pinned host memory."""
        weight_fp8, weight_scale = self._quantize_checkpoint_weight(weight_dict[self.weight_name])
        pin_weight = self._pinned_copy(weight_fp8)
        pin_weight_scale = self._pinned_copy(weight_scale)
        del weight_fp8, weight_scale
        pin_bias = None
        if self.bias_name is not None:
            bias = weight_dict[self.bias_name].to(torch.float32)
            pin_bias = self._pinned_copy(bias)
            del bias
        self.weight = None
        self.weight_scale = None
        self.bias = None
        self.pin_weight = pin_weight
        self.pin_weight_scale = pin_weight_scale
        self.pin_bias = pin_bias
        self._drop_source(weight_dict)

    def _load_device_buffers(self, weight_dict) -> None:
        """Device slot (create_cuda_buffer=True): allocate FP8 buffers and prefill from template block."""
        weight_fp8, weight_scale = self._quantize_checkpoint_weight(weight_dict[self.weight_name])
        self.weight_cuda_buffer = weight_fp8
        self.weight_scale_cuda_buffer = weight_scale
        self.weight = self.weight_cuda_buffer
        self.weight_scale = self.weight_scale_cuda_buffer
        if self.bias_name is not None:
            self.bias_cuda_buffer = weight_dict[self.bias_name].to(AI_DEVICE, dtype=torch.float32)
            self.bias = self.bias_cuda_buffer
        else:
            self.bias_cuda_buffer = None
            self.bias = None

    def _load_device(self, weight_dict) -> None:
        """Resident / non-offload block: keep the original online device quantize path."""
        weight_fp8, weight_scale = self._quantize_checkpoint_weight(weight_dict[self.weight_name])
        self.weight = weight_fp8
        self.weight_scale = weight_scale
        self.bias = weight_dict[self.bias_name].to(AI_DEVICE, dtype=torch.float32) if self.bias_name is not None else None
        self._drop_source(weight_dict)

    def load(self, weight_dict):
        if self.create_cpu_buffer or self.lazy_load or not isinstance(weight_dict, MutableMapping):
            raise ValueError("mxfp8-npu supports resident BF16/FP16 online checkpoints or offline MXFP8 leaves only (no lazy_load/cpu_buffer)")
        self.validate_runtime()
        weight = weight_dict[self.weight_name]
        if weight.dtype == torch.float8_e4m3fn:
            # Offline pre-quantized MXFP8 weight (+ E8M0 group-32 scale under ``<name>_scale``).
            if self.create_cuda_buffer:
                self._load_offline_device_buffers(weight_dict)
            elif weight.device.type == "cpu":
                self._load_offline_pinned_cpu(weight_dict)
            else:
                self._load_offline_device(weight_dict)
            return
        if self.create_cuda_buffer:
            self._load_device_buffers(weight_dict)
        elif weight.device.type == "cpu":
            self._load_pinned_cpu(weight_dict)
        else:
            self._load_device(weight_dict)

    def apply(self, input_tensor):
        if input_tensor.dtype not in (torch.bfloat16, torch.float16):
            raise TypeError(f"mxfp8-npu expects BF16/FP16 activations, got {input_tensor.dtype}")
        if input_tensor.shape[-1] != self.weight.shape[0]:
            raise ValueError(f"mxfp8-npu input K={input_tensor.shape[-1]} does not match weight K={self.weight.shape[0]}")

        original_shape = input_tensor.shape
        input_tensor = input_tensor.reshape(-1, original_shape[-1])
        input_quant, input_scale = torch_npu.npu_dynamic_mx_quant(input_tensor, dst_type=torch.float8_e4m3fn)
        bias = self._get_actual_bias()
        if bias is not None and bias.dtype != torch.float32:
            bias = bias.to(torch.float32)
        scale_dtype = torch_npu.float8_e8m0fnu
        output = torch_npu.npu_quant_matmul(
            input_quant,
            self.weight,
            self.weight_scale,
            scale_dtype=scale_dtype,
            pertoken_scale=input_scale,
            pertoken_scale_dtype=scale_dtype,
            bias=bias,
            output_dtype=input_tensor.dtype,
            group_sizes=[1, 1, 32],
        )
        return output.reshape(*original_shape[:-1], self.weight.shape[1])


@PLATFORM_MM_WEIGHT_REGISTER("mxfp4-npu")
class MMWeightWmxfp4Amxfp4dynamicNpu(MMWeightQuantTemplate):
    """Online W4A4 MXFP4 for Ascend NPU using group-32 E8M0 scales.

    The checkpoint weight ``[N, K]`` is quantized online to FP4 E2M1 (two
    values per byte) with group-32 E8M0 scales.  The runtime layout keeps the
    packed weight as ``[N, K // 2]`` uint8 and the scales as ``[N, ceil(K / 64), 2]``
    uint8 (pairs of E8M0 bytes), i.e. the *row-major* packed layout returned by
    ``npu_dynamic_mx_quant``; ``apply`` passes ``weight.transpose(0, 1)`` and
    ``weight_scale.transpose(0, 1)`` to ``npu_quant_matmul``.  TorchNPU only
    recognises the packed FP4 K dimension (``group_sizes=[1, 1, 32]``) when x2
    and its scale are both transposed views, so the stored tensors must stay
    row-major (never pre-transposed to ``[K // 2, N]``).

    Block CPU offload support mirrors the MXFP8 sibling: offloaded CPU blocks
    and their device slots store the quantized FP4 weight and its E8M0 scale
    so prefetch only copies quantized tensors.
    """

    @staticmethod
    def validate_runtime():
        """Check the required TorchNPU interfaces before loading the checkpoint."""
        if AI_DEVICE != "npu":
            raise RuntimeError("mxfp4-npu requires an Ascend NPU device")
        required = ("npu_dynamic_mx_quant", "npu_quant_matmul", "float4_e2m1fn_x2", "float8_e8m0fnu")
        if torch_npu is None or not all(hasattr(torch_npu, name) for name in required):
            raise RuntimeError("mxfp4-npu requires TorchNPU with MXFP4 quantization, matmul and E8M0 support")

    @staticmethod
    def _pinned_copy(tensor: torch.Tensor) -> torch.Tensor:
        """Copy a tensor to pinned CPU memory (falls back to plain CPU on failure)."""
        try:
            host = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
        except Exception:
            host = torch.empty(tensor.shape, dtype=tensor.dtype)
        host.copy_(tensor)
        return host

    @staticmethod
    def _pair_scale(scale: torch.Tensor) -> torch.Tensor:
        """Return the E8M0 scale as ``[rows, groups // 2, 2]`` uint8."""
        if scale.dim() == 2:
            return scale.reshape(scale.shape[0], -1, 2)
        return scale

    def _quantize_checkpoint_weight(self, weight: torch.Tensor):
        """Quantize a 2D checkpoint weight ``[N, K]`` to the final inference layout."""
        if weight.dim() != 2:
            raise ValueError(f"mxfp4-npu expects a 2D weight, got {tuple(weight.shape)} for {self.weight_name}")
        if weight.dtype not in (torch.bfloat16, torch.float16):
            raise TypeError(f"mxfp4-npu expects BF16/FP16 weights, got {weight.dtype} for {self.weight_name}")
        if weight.shape[1] % 32 != 0:
            raise ValueError(f"mxfp4-npu requires the K dimension to be divisible by 32 for {self.weight_name}")
        weight_dev = weight.to(AI_DEVICE).contiguous()
        weight_fp4, weight_scale = torch_npu.npu_dynamic_mx_quant(weight_dev, dst_type=torch_npu.float4_e2m1fn_x2)
        del weight_dev
        # Keep the row-major packed layout: weight [N, K // 2], scale [N, K // 64, 2].
        # apply() transposes both (matching transposed views) for npu_quant_matmul.
        weight_fp4 = weight_fp4.contiguous()
        weight_scale = self._pair_scale(weight_scale).contiguous()
        return weight_fp4, weight_scale

    def _drop_source(self, weight_dict) -> None:
        for name in (self.weight_name, self.bias_name):
            if name is not None and name in weight_dict:
                del weight_dict[name]

    # ------------------------------------------------------------------
    # Offline MXFP4 weights (pre-quantized checkpoint leaves)
    # ------------------------------------------------------------------
    def _get_offline_inputs(self, weight_dict):
        weight = weight_dict[self.weight_name]
        scale_key = self.weight_name + "_scale"
        scale = weight_dict.get(scale_key)
        if scale is None:
            raise KeyError(f"offline mxfp4-npu requires {scale_key!r} alongside {self.weight_name!r}")
        return weight, scale

    @staticmethod
    def _offline_runtime_layout(weight: torch.Tensor, scale: torch.Tensor, weight_name: str):
        """Convert offline ``[N, K // 2]`` FP4 weight + ``[N, K // 32]`` scale to the runtime layout."""
        if weight.dtype != torch.uint8:
            raise TypeError(f"offline mxfp4-npu expects a uint8 (packed FP4) weight, got {weight.dtype} for {weight_name}")
        if weight.dim() != 2:
            raise ValueError(f"offline mxfp4-npu expects a 2D weight, got {tuple(weight.shape)} for {weight_name}")
        n, k_packed = weight.shape
        if k_packed % 32 != 0:
            raise ValueError(f"offline mxfp4-npu requires the packed K dimension to be divisible by 32 for {weight_name}, got {k_packed}")
        k = k_packed * 2
        if scale.dim() != 2 or tuple(scale.shape) != (n, k // 32):
            raise ValueError(f"offline mxfp4-npu expects weight_scale shape {(n, k // 32)} for {weight_name}, got {tuple(scale.shape)}")
        if scale.dtype == torch.uint8:
            s_u8 = scale
        elif getattr(torch, "float8_e8m0fnu", None) is not None and scale.dtype == torch.float8_e8m0fnu:
            s_u8 = scale.view(torch.uint8)
        else:
            raise TypeError(f"offline mxfp4-npu expects uint8/E8M0 weight_scale, got {scale.dtype} for {weight_name}")
        # Keep the row-major packed layout: weight [N, K // 2], scale [N, K // 64, 2].
        # apply() transposes both for npu_quant_matmul.
        return weight.contiguous(), s_u8.reshape(n, k // 64, 2).contiguous()

    def _drop_offline_source(self, weight_dict) -> None:
        for name in (self.weight_name, self.bias_name, self.weight_name + "_scale" if self.weight_name else None):
            if name is not None and name in weight_dict:
                del weight_dict[name]

    def _load_offline_pinned_cpu(self, weight_dict) -> None:
        """Offloaded CPU block: keep pre-quantized FP4 tensors in (pinned) host memory."""
        weight, scale = self._get_offline_inputs(weight_dict)
        if weight.device.type != "cpu":
            weight = weight.cpu()
        if scale.device.type != "cpu":
            scale = scale.cpu()
        weight_t, scale_t = self._offline_runtime_layout(weight, scale, self.weight_name)
        pin_weight = self._pinned_copy(weight_t)
        pin_weight_scale = self._pinned_copy(scale_t)
        del weight_t, scale_t
        pin_bias = None
        if self.bias_name is not None:
            bias = weight_dict[self.bias_name].to(torch.float32)
            pin_bias = self._pinned_copy(bias)
            del bias
        self.weight = None
        self.weight_scale = None
        self.bias = None
        self.pin_weight = pin_weight
        self.pin_weight_scale = pin_weight_scale
        self.pin_bias = pin_bias
        self._drop_offline_source(weight_dict)

    def _load_offline_device_buffers(self, weight_dict) -> None:
        """Device slot (create_cuda_buffer=True): allocate FP4 buffers from offline tensors."""
        weight, scale = self._get_offline_inputs(weight_dict)
        if weight.device.type != "cpu":
            weight = weight.cpu()
        if scale.device.type != "cpu":
            scale = scale.cpu()
        weight_t, scale_t = self._offline_runtime_layout(weight, scale, self.weight_name)
        self.weight_cuda_buffer = weight_t.to(AI_DEVICE)
        self.weight_scale_cuda_buffer = scale_t.to(AI_DEVICE)
        self.weight = self.weight_cuda_buffer
        self.weight_scale = self.weight_scale_cuda_buffer
        if self.bias_name is not None:
            self.bias_cuda_buffer = weight_dict[self.bias_name].to(AI_DEVICE, dtype=torch.float32)
            self.bias = self.bias_cuda_buffer
        else:
            self.bias_cuda_buffer = None
            self.bias = None

    def _load_offline_device(self, weight_dict) -> None:
        """Resident / non-offload block from offline pre-quantized tensors."""
        weight, scale = self._get_offline_inputs(weight_dict)
        if weight.device.type != "cpu":
            weight = weight.cpu()
        if scale.device.type != "cpu":
            scale = scale.cpu()
        weight_t, scale_t = self._offline_runtime_layout(weight, scale, self.weight_name)
        self.weight = weight_t.to(AI_DEVICE)
        self.weight_scale = scale_t.to(AI_DEVICE)
        self.bias = weight_dict[self.bias_name].to(AI_DEVICE, dtype=torch.float32) if self.bias_name is not None else None
        self._drop_offline_source(weight_dict)

    def _load_pinned_cpu(self, weight_dict) -> None:
        """Offloaded CPU block: quantize once and keep FP4 tensors in pinned host memory."""
        weight_fp4, weight_scale = self._quantize_checkpoint_weight(weight_dict[self.weight_name])
        pin_weight = self._pinned_copy(weight_fp4)
        pin_weight_scale = self._pinned_copy(weight_scale)
        del weight_fp4, weight_scale
        pin_bias = None
        if self.bias_name is not None:
            bias = weight_dict[self.bias_name].to(torch.float32)
            pin_bias = self._pinned_copy(bias)
            del bias
        self.weight = None
        self.weight_scale = None
        self.bias = None
        self.pin_weight = pin_weight
        self.pin_weight_scale = pin_weight_scale
        self.pin_bias = pin_bias
        self._drop_source(weight_dict)

    def _load_device_buffers(self, weight_dict) -> None:
        """Device slot (create_cuda_buffer=True): allocate FP4 buffers and prefill from template block."""
        weight_fp4, weight_scale = self._quantize_checkpoint_weight(weight_dict[self.weight_name])
        self.weight_cuda_buffer = weight_fp4
        self.weight_scale_cuda_buffer = weight_scale
        self.weight = self.weight_cuda_buffer
        self.weight_scale = self.weight_scale_cuda_buffer
        if self.bias_name is not None:
            self.bias_cuda_buffer = weight_dict[self.bias_name].to(AI_DEVICE, dtype=torch.float32)
            self.bias = self.bias_cuda_buffer
        else:
            self.bias_cuda_buffer = None
            self.bias = None

    def _load_device(self, weight_dict) -> None:
        """Resident / non-offload block: keep the original online device quantize path."""
        weight_fp4, weight_scale = self._quantize_checkpoint_weight(weight_dict[self.weight_name])
        self.weight = weight_fp4
        self.weight_scale = weight_scale
        self.bias = weight_dict[self.bias_name].to(AI_DEVICE, dtype=torch.float32) if self.bias_name is not None else None
        self._drop_source(weight_dict)

    def load(self, weight_dict):
        if self.create_cpu_buffer or self.lazy_load or not isinstance(weight_dict, MutableMapping):
            raise ValueError("mxfp4-npu supports resident BF16/FP16 online checkpoints or offline MXFP4 leaves only (no lazy_load/cpu_buffer)")
        self.validate_runtime()
        weight = weight_dict[self.weight_name]
        if weight.dtype == torch.uint8:
            # Offline pre-quantized MXFP4 weight (+ E8M0 group-32 scale under ``<name>_scale``).
            if self.create_cuda_buffer:
                self._load_offline_device_buffers(weight_dict)
            elif weight.device.type == "cpu":
                self._load_offline_pinned_cpu(weight_dict)
            else:
                self._load_offline_device(weight_dict)
            return
        if self.create_cuda_buffer:
            self._load_device_buffers(weight_dict)
        elif weight.device.type == "cpu":
            self._load_pinned_cpu(weight_dict)
        else:
            self._load_device(weight_dict)

    def apply(self, input_tensor):
        if input_tensor.dtype not in (torch.bfloat16, torch.float16):
            raise TypeError(f"mxfp4-npu expects BF16/FP16 activations, got {input_tensor.dtype}")
        if input_tensor.shape[-1] != self.weight.shape[1] * 2:
            raise ValueError(f"mxfp4-npu input K={input_tensor.shape[-1]} does not match weight K={self.weight.shape[1] * 2}")

        original_shape = input_tensor.shape
        input_tensor = input_tensor.reshape(-1, original_shape[-1])
        input_quant, input_scale = torch_npu.npu_dynamic_mx_quant(input_tensor, dst_type=torch_npu.float4_e2m1fn_x2)
        bias = self._get_actual_bias()
        if bias is not None and bias.dtype != torch.float32:
            bias = bias.to(torch.float32)
        scale_dtype = torch_npu.float8_e8m0fnu
        output = torch_npu.npu_quant_matmul(
            input_quant,
            self.weight.transpose(0, 1),
            self.weight_scale.transpose(0, 1),
            scale_dtype=scale_dtype,
            x1_dtype=torch_npu.float4_e2m1fn_x2,
            x2_dtype=torch_npu.float4_e2m1fn_x2,
            pertoken_scale=input_scale,
            pertoken_scale_dtype=scale_dtype,
            bias=bias,
            output_dtype=input_tensor.dtype,
            group_sizes=[1, 1, 32],
        )
        return output.reshape(*original_shape[:-1], self.weight.shape[0])
