"""Ascend SDXL normalization with FP32 parameters and BF16 output."""

import torch
import torch.nn.functional as F

from lightx2v_platform.ops.norm.norm_template import LayerNormWeightTemplate
from lightx2v_platform.registry_factory import PLATFORM_LAYERNORM_WEIGHT_REGISTER


@PLATFORM_LAYERNORM_WEIGHT_REGISTER("sdxl_unet")
class SDXLMixedLayerNorm(LayerNormWeightTemplate):
    def apply(self, x):
        return self._apply(x, 2)

    def apply_cfg_positive(self, x):
        # Only the positive slice of the validated CFG pair uses this layout.
        return self._apply(x, 1)

    def _apply(self, x, batch):
        mixed = x.shape == (batch, 1024, 1280) and x.dtype == torch.bfloat16 and x.is_contiguous() and self.eps == 1e-5 and not torch.is_grad_enabled()
        with torch.autocast("npu", enabled=False):
            return F.layer_norm(x if mixed else x.float(), (x.shape[-1],), self.weight, self.bias, self.eps).to(x.dtype)
