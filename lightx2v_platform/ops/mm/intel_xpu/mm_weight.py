"""Intel XPU matrix multiplication weight implementations."""

import torch
import torch.distributed as dist

from lightx2v.utils.envs import GET_DTYPE
from lightx2v_platform.ops.mm.template import MMWeightQuantTemplate
from lightx2v_platform.registry_factory import PLATFORM_MM_WEIGHT_REGISTER

try:
    import sycl_kernels
except ImportError:
    sycl_kernels = None


_INTEL_TENSOR_PARALLEL_CLASS = None


def _get_intel_tensor_parallel_class():
    """Build the subclass after the common TensorParallel class is registered."""
    global _INTEL_TENSOR_PARALLEL_CLASS
    if _INTEL_TENSOR_PARALLEL_CLASS is None:
        # Imported lazily: platform ops register before the framework registry exists.
        from lightx2v.utils.registry_factory import MM_WEIGHT_REGISTER

        tensor_parallel_class = MM_WEIGHT_REGISTER["TensorParallel"]

        class IntelTensorParallelWeight(tensor_parallel_class):
            """Tensor-parallel linear layer with a large-world oneCCL workaround."""

            def apply(self, input_tensor):
                output = self._mm.apply(input_tensor)

                if self.split_dim == "row" and self.reduce_output and self.tp_size > 1 and self.tp_group is not None:
                    if self.tp_size <= 2:
                        dist.all_reduce(output, op=dist.ReduceOp.SUM, group=self.tp_group)
                    else:
                        # Avoid the large-world oneCCL all-reduce path that has
                        # previously hung on eight-device configurations.
                        partials = [torch.empty_like(output) for _ in range(self.tp_size)]
                        dist.all_gather(partials, output.contiguous(), group=self.tp_group)
                        output.copy_(partials[0])
                        for partial in partials[1:]:
                            output.add_(partial)

                    if self._row_split_bias is not None:
                        output = output + self._row_split_bias

                return output

        _INTEL_TENSOR_PARALLEL_CLASS = IntelTensorParallelWeight
    return _INTEL_TENSOR_PARALLEL_CLASS


@PLATFORM_MM_WEIGHT_REGISTER("IntelTensorParallel")
class IntelTensorParallel:
    """Lazily construct the Intel XPU tensor-parallel MM wrapper."""

    def __new__(cls, *args, **kwargs):
        return _get_intel_tensor_parallel_class()(*args, **kwargs)


@PLATFORM_MM_WEIGHT_REGISTER("int8-intel-xpu")
class MMWeightInt8IntelXpu(MMWeightQuantTemplate):
    """Dynamic per-token W8A8 linear backed by the Intel XPU extension."""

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
        super().__init__(
            weight_name,
            bias_name,
            create_cuda_buffer,
            create_cpu_buffer,
            lazy_load,
            lazy_load_file,
            is_post_adapter,
            lora_prefix,
            lora_path,
        )
        self.load_func = self.load_int8_perchannel_sym
        # The extension consumes the checkpoint's native Linear [N, K]
        # layout. Other quant backends commonly transpose it to [K, N].
        self.weight_need_transpose = False
        self.scale_force_fp32 = True
        self.bias_force_fp32 = True

    def apply(self, input_tensor):
        if sycl_kernels is None or not hasattr(sycl_kernels, "onednn_w8a8_int8"):
            raise RuntimeError("int8-intel-xpu requires a lightx2v_kernel/intel_xpu build that exports sycl_kernels.onednn_w8a8_int8")
        if input_tensor.dtype not in (torch.float16, torch.bfloat16):
            raise RuntimeError(f"int8-intel-xpu requires FP16/BF16 activations, got {input_tensor.dtype} for {self.weight_name}")

        original_shape = input_tensor.shape[:-1]
        input_2d = input_tensor.reshape(-1, input_tensor.shape[-1]).contiguous()
        bias = self.bias if hasattr(self, "bias") else None
        output = sycl_kernels.onednn_w8a8_int8(
            input_2d,
            self.weight.contiguous(),
            self.weight_scale.reshape(-1).float().contiguous(),
            bias,
        )
        return output.reshape(*original_shape, self.weight.shape[0])


@PLATFORM_MM_WEIGHT_REGISTER("fp8-intel-xpu")
class MMWeightFp8IntelXpu(MMWeightQuantTemplate):
    """Per-output-channel FP8 linear backed by the Intel XPU extension."""

    def __init__(
        self,
        weight_name,
        bias_name,
        create_cuda_buffer=False,
        create_cpu_buffer=False,
        lazy_load=False,
        lazy_load_file=None,
        is_post_adapter=False,
        lora_prefix=None,
        lora_path="",
    ):
        super().__init__(
            weight_name,
            bias_name,
            create_cuda_buffer,
            create_cpu_buffer,
            lazy_load,
            lazy_load_file,
            is_post_adapter,
            lora_prefix,
            lora_path,
        )
        self.load_func = self.load_fp8_perchannel_sym
        self.weight_need_transpose = False
        # The platform template fixes infer_dtype to BF16; follow DTYPE like the core template.
        self.infer_dtype = GET_DTYPE()

    def apply(self, input_tensor):
        if sycl_kernels is not None:
            try:
                return sycl_kernels.onednn_w8a16_fp8(
                    input_tensor,
                    self.weight,
                    self.weight_scale.to(torch.float),
                    self._get_actual_bias(),
                )
            except RuntimeError:
                pass

        infer_dtype = self.infer_dtype
        squeeze_output = False
        if input_tensor.dim() == 3 and input_tensor.shape[0] == 1:
            input_tensor = input_tensor.squeeze(0)
            squeeze_output = True
        input_tensor = input_tensor.to(infer_dtype)
        weight = self.weight.to(infer_dtype) * self.weight_scale.to(infer_dtype)
        bias = self._get_actual_bias()
        bias = bias.to(infer_dtype) if bias is not None else None
        output = torch.nn.functional.linear(input_tensor, weight, bias)
        if squeeze_output:
            output = output.unsqueeze(0)
        return output
