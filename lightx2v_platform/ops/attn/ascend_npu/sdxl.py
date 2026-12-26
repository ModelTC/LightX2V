"""Optional dense BSH attention for the SDXL base UNet."""

import os

import torch

from lightx2v_platform.ops.attn.template import AttnWeightTemplate
from lightx2v_platform.registry_factory import PLATFORM_ATTN_WEIGHT_REGISTER


@PLATFORM_ATTN_WEIGHT_REGISTER("sdxl_unet")
class SDXLBSHAttention(AttnWeightTemplate):
    def __init__(self):
        super().__init__("sdxl_unet")

    @staticmethod
    def prepare_block_ops(request, context, w):
        # The caller has already checked CFG and force_zeros_for_empty_prompt.
        if os.getenv("LIGHTX2V_SDXL_ASCEND_ZERO_CFG", "1") != "1" or torch.npu.get_device_name(context.device) != "Ascend910B2C":
            return None
        if context.shape != (2, 77, 2048) or context.dtype != torch.bfloat16 or tuple(request.size) != (1024, 1024):
            return None
        if any(value is not None for value in (request.negative_prompt, request.negative_prompt_2, request.prompt_embeds, request.negative_prompt_embeds)):
            return None
        if any(name.endswith(".attn2.to_v.bias") for name in w.tensors):
            return None
        from lightx2v_platform.ops.utils.ascend_npu.sdxl import SDXLZeroCFGBlockOps

        return SDXLZeroCFGBlockOps()

    def apply(self, q, k, v):
        if q.shape[-1] != 64 or q.dtype != torch.bfloat16:
            from lightx2v.common.ops.attn.torch_sdpa import TorchSDPAWeight

            return TorchSDPAWeight().apply(q, k, v)

        import torch_npu

        heads = q.shape[2]
        return torch_npu.npu_fusion_attention(q.flatten(2), k.flatten(2), v.flatten(2), heads, "BSH", scale=64**-0.5, keep_prob=1.0)[0]
