import torch
import torch.nn.functional as F

from lightx2v_platform.ops.norm.norm_template import LayerNormWeightTemplate
from lightx2v_platform.registry_factory import PLATFORM_LAYERNORM_WEIGHT_REGISTER

try:
    import ixformer.inference.functions as ixf
except (ImportError, OSError):
    ixf = None


_IXFORMER_LAYER_NORM_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@PLATFORM_LAYERNORM_WEIGHT_REGISTER("iluvatar_layer_norm")
class IluvatarLayerNormWeight(LayerNormWeightTemplate):
    def __init__(self, weight_name=None, bias_name=None, create_cuda_buffer=False, create_cpu_buffer=False, lazy_load=False, lazy_load_file=None, is_post_adapter=False, eps=1e-6, **kwargs):
        super().__init__(weight_name, bias_name, create_cuda_buffer, create_cpu_buffer, lazy_load, lazy_load_file, is_post_adapter, eps)

    @staticmethod
    def _resolve_param(param, input_tensor):
        if param is None:
            return None
        if param.device != input_tensor.device:
            param = param.to(device=input_tensor.device)
        if param.dtype != input_tensor.dtype:
            param = param.to(dtype=input_tensor.dtype)
        return param.contiguous() if not param.is_contiguous() else param

    def apply(self, input_tensor):
        weight = getattr(self, "weight", None)
        if weight is None:
            weight = getattr(self, "pin_weight", None)
        bias = getattr(self, "bias", None)
        if bias is None:
            bias = getattr(self, "pin_bias", None)

        weight = self._resolve_param(weight, input_tensor)
        bias = self._resolve_param(bias, input_tensor)

        use_ixformer = (
            ixf is not None
            and input_tensor.device.type == "cuda"
            and input_tensor.dtype in _IXFORMER_LAYER_NORM_DTYPES
            and input_tensor.numel() > 0
            and weight is not None
            and bias is not None
            and (callable(getattr(ixf, "residual_layer_norm", None)) or callable(getattr(ixf, "layer_norm", None)))
        )
        if not use_ixformer:
            return F.layer_norm(input_tensor, (input_tensor.shape[-1],), weight, bias, self.eps)

        input_tensor = input_tensor.contiguous()
        residual_ln = getattr(ixf, "residual_layer_norm", None)
        if callable(residual_ln):
            output, _ = residual_ln(input_tensor, weight, bias, residual=None, eps=self.eps)
            return output
        return ixf.layer_norm(input_tensor, [input_tensor.shape[-1]], weight, bias, self.eps)
