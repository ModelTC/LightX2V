"""SDXL base UNet operators for MLU590."""

import os

import torch
import torch.nn.functional as F

from lightx2v_platform.ops.attn.cambricon_mlu.flash_attn import MluFlashAttnWeight, tmo
from lightx2v_platform.ops.norm.norm_template import LayerNormWeightTemplate


class SDXLMixedLayerNorm(LayerNormWeightTemplate):
    def apply(self, x):
        with torch.autocast("mlu", enabled=False):
            return F.layer_norm(x, (x.shape[-1],), self.weight, self.bias, self.eps)


class SDXLUNetOps:
    attention_cls = MluFlashAttnWeight
    norm_cls = SDXLMixedLayerNorm
    memory_format = torch.channels_last

    @staticmethod
    def available():
        return hasattr(tmo, "flash_attention") and hasattr(tmo, "active")

    @staticmethod
    def supports(sample, context):
        return sample.shape == (2, 4, 128, 128) and context.shape == (2, 77, 2048)

    @staticmethod
    def request_cache(request, weights, steps, do_cfg, context):
        if do_cfg and context.device.type == "mlu" and context.shape == (2, 77, 2048) and tuple(request.size) == (1024, 1024) and os.getenv("SDXL_MLU_CFG", "tensor") in ("tensor", "bang"):
            from .sdxl_cfg import RequestCache

            return RequestCache(request, weights, steps)
        return {}

    @staticmethod
    def prepare_weights(tensors):
        packed = tensors.copy()
        for name, tensor in tensors.items():
            if tensor.ndim == 4:
                packed[name] = tensor.contiguous(memory_format=torch.channels_last)
            elif name.endswith((".ff.net.0.proj.weight", ".ff.net.0.proj.bias")):
                # The gated TMO kernel activates the first half. SDXL stores the gate second.
                value, gate = tensor.chunk(2, dim=0)
                packed[name] = torch.cat((gate, value))
        return packed

    @staticmethod
    def geglu(x):
        return tmo.active(x, "gelu", True, gelu_approximate="none")
