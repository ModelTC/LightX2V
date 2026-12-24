import torch

from lightx2v_platform.ops.norm.norm_template import RMSWeightTemplate
from lightx2v_platform.registry_factory import PLATFORM_RMS_WEIGHT_REGISTER

try:
    import ixformer.inference.functions as ixf
except (ImportError, OSError):
    ixf = None


_IXFORMER_RMS_NORM_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _torch_rms_norm(input_tensor, weight, eps):
    x = input_tensor.float()
    output = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        output = output * weight.float()
    return output.to(input_tensor.dtype)


@PLATFORM_RMS_WEIGHT_REGISTER("iluvatar_rms_norm")
class IluvatarRmsNormWeight(RMSWeightTemplate):
    def __init__(self, weight_name, create_cuda_buffer=False, create_cpu_buffer=False, lazy_load=False, lazy_load_file=None, is_post_adapter=False, eps=0.000001):
        super().__init__(weight_name, create_cuda_buffer, create_cpu_buffer, lazy_load, lazy_load_file, is_post_adapter, eps)

    @staticmethod
    def _resolve_weight(weight, input_tensor):
        if weight is None:
            return None
        if weight.device != input_tensor.device:
            weight = weight.to(device=input_tensor.device)
        if weight.dtype != input_tensor.dtype:
            weight = weight.to(dtype=input_tensor.dtype)
        return weight.contiguous() if not weight.is_contiguous() else weight

    def apply(self, input_tensor):
        # CPU-offloaded weights may only have the pinned copy until the owning
        # block is moved to the device.  Keep the Torch fallback usable for
        # both loading layouts and for CPU tests.
        weight = getattr(self, "weight", None)
        if weight is None:
            weight = getattr(self, "pin_weight", None)

        use_ixformer = (
            ixf is not None and input_tensor.device.type == "cuda" and input_tensor.dtype in _IXFORMER_RMS_NORM_DTYPES and input_tensor.numel() > 0 and getattr(ixf, "rms_norm", None) is not None
        )
        if not use_ixformer or weight is None:
            weight = self._resolve_weight(weight, input_tensor)
            return _torch_rms_norm(input_tensor, weight, self.eps)

        weight = self._resolve_weight(weight, input_tensor)
        input_tensor = input_tensor.contiguous()
        return ixf.rms_norm(input_tensor, weight, self.eps)
