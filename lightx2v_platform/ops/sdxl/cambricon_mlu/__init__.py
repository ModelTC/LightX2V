"""SDXL base UNet operators for MLU590."""

import os
import zlib
from pathlib import Path

import torch
import torch.nn.functional as F

from lightx2v_platform.ops.norm.norm_template import LayerNormWeightTemplate
from lightx2v_platform.registry_factory import PLATFORM_ATTN_WEIGHT_REGISTER, PLATFORM_LAYERNORM_WEIGHT_REGISTER

from .. import SDXLOps, UNetState
from .cfg_merge import merge


@PLATFORM_LAYERNORM_WEIGHT_REGISTER("sdxl_mlu_packed")
class SDXLMixedLayerNorm(LayerNormWeightTemplate):
    def apply(self, x):
        with torch.autocast("mlu", enabled=False):
            return F.layer_norm(x, (x.shape[-1],), self.weight, self.bias, self.eps)


class MLUOps(SDXLOps):
    @staticmethod
    def available():
        from lightx2v_platform.ops.attn.cambricon_mlu.flash_attn import tmo

        return os.getenv("LIGHTX2V_SDXL_MLU_OPTIMIZE", "1") != "0" and torch.mlu.get_device_name().startswith("MLU590") and hasattr(tmo, "flash_attention") and hasattr(tmo, "active")

    def bind(self, infer_cls, config, weights):
        fallback = super().bind(infer_cls, config, weights)
        packed = type(weights)(self.prepare_weights(weights.tensors), PLATFORM_LAYERNORM_WEIGHT_REGISTER["sdxl_mlu_packed"])
        fast = infer_cls(config, attention=PLATFORM_ATTN_WEIGHT_REGISTER["mlu_flash_attn"](), activation=self.geglu, memory_format=torch.channels_last)

        def run(**inputs):
            if inputs["sample"].shape == (2, 4, 128, 128) and inputs["context"].shape == (2, 77, 2048):
                return fast.infer(packed, **inputs)
            return fallback(**inputs)

        return run

    def request_state(self, request, weights, steps, do_cfg, context):
        mode = os.getenv("SDXL_MLU_CFG", "tensor")
        zero = (
            do_cfg
            and mode in ("tensor", "bang")
            and context.shape == (2, 77, 2048)
            and tuple(request.size) == (1024, 1024)
            and request.negative_prompt is None
            and request.negative_prompt_embeds is None
            and weights.force_zeros_for_empty_prompt
        )
        reuse = ()
        if zero and steps == 30 and request.timesteps is None and request.sigmas is None and request.denoising_end is None:
            policy = os.getenv("SDXL_MLU_COARSE", "off")
            reuse = {"six": range(9, 25, 3), "ten": range(7, 27, 2)}.get(policy, ())
        state = UNetState(cache=True, zero_cfg=zero, reuse_steps=reuse)
        if zero and mode == "bang" and Path(__file__).with_name("cfg.so").is_file():
            state.merge = merge
        return state

    def save_image(self, picture, path):
        options = {"compress_level": 1, "compress_type": zlib.Z_RLE} if path.suffix.lower() == ".png" else {}
        picture.save(path, **options)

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
        import torch_mlu_ops as tmo

        return tmo.active(x, "gelu", True, gelu_approximate="none")
