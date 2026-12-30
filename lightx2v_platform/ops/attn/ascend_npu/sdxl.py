"""Optional dense BSH attention for the SDXL base UNet."""

import torch

from lightx2v_platform.ops.attn.template import AttnWeightTemplate
from lightx2v_platform.registry_factory import PLATFORM_ATTN_WEIGHT_REGISTER


@PLATFORM_ATTN_WEIGHT_REGISTER("sdxl_unet")
class SDXLBSHAttention(AttnWeightTemplate):
    def __init__(self):
        super().__init__("sdxl_unet")

    def apply(self, q, k, v):
        if q.shape[-1] != 64 or q.dtype != torch.bfloat16:
            from lightx2v.common.ops.attn.torch_sdpa import TorchSDPAWeight

            return TorchSDPAWeight().apply(q, k, v)

        import torch_npu

        heads = q.shape[2]
        return torch_npu.npu_fusion_attention(q.flatten(2), k.flatten(2), v.flatten(2), heads, "BSH", scale=64**-0.5, keep_prob=1.0)[0]
