"""DCU W8A8 with dynamic symmetric activation quantization and INT32 accumulation."""

import torch

from lightx2v_platform.ops.mm.template import MMWeightQuantTemplate
from lightx2v_platform.registry_factory import PLATFORM_MM_WEIGHT_REGISTER


@PLATFORM_MM_WEIGHT_REGISTER("int8-hygon-dcu")
class MMWeightWint8channelAint8channeldynamicHygonDcu(MMWeightQuantTemplate):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.load_func = self.load_int8_perchannel_sym
        self.weight_need_transpose = True

    def apply(self, input_tensor):
        x = input_tensor.reshape(-1, input_tensor.shape[-1])
        scale = x.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127.0
        a = (x.float() / scale).round().clamp(-127, 127).to(torch.int8).contiguous()
        try:
            acc = torch._int_mm(a, self.weight).float()
        except (NotImplementedError, AttributeError):
            # DCU builds without an integer GEMM operator.
            acc = a.float() @ self.weight.float()
        out = acc * scale * self.weight_scale.reshape(1, -1).float()
        if self.bias is not None:
            out += self.bias
        return out.to(input_tensor.dtype).view(*input_tensor.shape[:-1], self.weight.shape[1])
