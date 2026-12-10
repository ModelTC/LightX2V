import torch
import torch.distributed as dist

from lightx2v_platform.ops.norm.norm_template import RMSWeightTemplate
from lightx2v_platform.registry_factory import PLATFORM_RMS_WEIGHT_REGISTER

try:
    import sycl_kernels as _sycl_kernels

    _rms_norm = _sycl_kernels.rms_norm
    _has_rms_norm = _sycl_kernels.has_rms_norm()
except (ImportError, RuntimeError):
    _has_rms_norm = False
    _rms_norm = None


@PLATFORM_RMS_WEIGHT_REGISTER("intel_xpu")
class IntelXpuRMSWeight(RMSWeightTemplate):
    """ESIMD RMSNorm with a torch fallback for unsupported contracts."""

    def apply(self, input_tensor):
        weight = getattr(self, "weight", None)
        if weight is None:
            return torch.nn.functional.rms_norm(input_tensor, (input_tensor.shape[-1],), eps=self.eps)

        hidden_size = input_tensor.shape[-1]
        use_esimd = (
            _has_rms_norm
            and _rms_norm is not None
            and input_tensor.device.type == "xpu"
            and weight.device == input_tensor.device
            and input_tensor.dtype == weight.dtype
            and input_tensor.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and 0 < hidden_size <= 8192
            and hidden_size % 32 == 0
            and self.sensitive_layer_dtype == self.infer_dtype
        )
        if use_esimd:
            original_shape = input_tensor.shape
            flat_input = input_tensor.contiguous().view(-1, hidden_size)
            return _rms_norm(weight.contiguous(), flat_input, self.eps).view(original_shape)

        compute_input = input_tensor
        compute_weight = weight
        if self.sensitive_layer_dtype != self.infer_dtype:
            compute_input = input_tensor.float()
            compute_weight = weight.float()
        return torch.nn.functional.rms_norm(
            compute_input,
            (hidden_size,),
            weight=compute_weight,
            eps=self.eps,
        ).to(input_tensor.dtype)


_TENSOR_PARALLEL_RMS_CLASS = None


def _get_tensor_parallel_rms_class():
    """Build the subclass after the common TensorParallelFP32 class is registered."""
    global _TENSOR_PARALLEL_RMS_CLASS
    if _TENSOR_PARALLEL_RMS_CLASS is None:
        # Imported lazily: platform ops register before the framework registry exists.
        from lightx2v.utils.registry_factory import RMS_WEIGHT_REGISTER

        tensor_parallel_rms_class = RMS_WEIGHT_REGISTER["TensorParallelFP32"]

        class TensorParallelRMSWeight(tensor_parallel_rms_class):
            """Tensor-parallel RMSNorm with a large-world oneCCL workaround."""

            def apply(self, input_tensor):
                input_fp32 = input_tensor.float()
                local_sum = input_fp32.square().sum(dim=-1, keepdim=True)
                if self.tp_size > 1 and self.tp_group is not None:
                    if self.tp_size <= 2:
                        dist.all_reduce(local_sum, op=dist.ReduceOp.SUM, group=self.tp_group)
                    else:
                        partials = [torch.empty_like(local_sum) for _ in range(self.tp_size)]
                        dist.all_gather(partials, local_sum.contiguous(), group=self.tp_group)
                        local_sum.copy_(partials[0])
                        for partial in partials[1:]:
                            local_sum.add_(partial)

                global_hidden_dim = input_tensor.shape[-1] * self.tp_size
                output = input_fp32 * torch.rsqrt(local_sum / global_hidden_dim + self.eps)
                weight = self._get_actual_weight()
                if weight is not None:
                    output = output * weight.float()
                return output.to(input_tensor.dtype)

        _TENSOR_PARALLEL_RMS_CLASS = TensorParallelRMSWeight
    return _TENSOR_PARALLEL_RMS_CLASS


@PLATFORM_RMS_WEIGHT_REGISTER("IntelTensorParallelFP32")
class IntelTensorParallelRMSWeight:
    """Lazily construct the Intel XPU tensor-parallel RMSNorm wrapper."""

    def __new__(cls, *args, **kwargs):
        return _get_tensor_parallel_rms_class()(*args, **kwargs)
