"""SDXL base block specializations for Ascend 910B2C."""

import os
from contextlib import contextmanager

import torch
import torch.nn.functional as F

from lightx2v_platform.registry_factory import PLATFORM_ATTN_WEIGHT_REGISTER

from . import SDXLOps, UNetState


class AscendOps(SDXLOps):
    @staticmethod
    @contextmanager
    def precision():
        """Disable HF32 only for models that require full FP32 arithmetic."""
        conv, matmul = torch.npu.conv, torch.npu.matmul
        previous = conv.allow_hf32, matmul.allow_hf32
        try:
            conv.allow_hf32 = matmul.allow_hf32 = False
            yield
        finally:
            conv.allow_hf32, matmul.allow_hf32 = previous

    def request_state(self, request, weights, steps, do_cfg, context):
        enabled = (
            do_cfg
            and weights.force_zeros_for_empty_prompt
            and "sdxl_unet" in PLATFORM_ATTN_WEIGHT_REGISTER
            and os.getenv("LIGHTX2V_SDXL_ASCEND_ZERO_CFG", "1") == "1"
            and context.shape == (2, 77, 2048)
            and tuple(request.size) == (1024, 1024)
            and request.negative_prompt is None
            and request.negative_prompt_2 is None
            and request.prompt_embeds is None
            and request.negative_prompt_embeds is None
            and torch.npu.get_device_name(context.device) == "Ascend910B2C"
            and not any(name.endswith(".attn2.to_v.bias") for name in weights.unet.tensors)
        )
        return AscendState() if enabled else UNetState()


class AscendState(UNetState):
    def __init__(self):
        super().__init__(cache=True, zero_cfg=True)
        self.ff_views = {}

    def project_geglu(self, w, block, x, activation):
        # Split output rows before the GEMM. Both BF16 outputs are dense, avoiding
        # two strided activation slices and retaining BF16 rounding after GELU.
        if block not in self.ff_views:
            p = block + ".ff.net.0.proj"
            weight = w.tensors[p + ".weight"].chunk(2)
            bias = w.tensors[p + ".bias"].chunk(2) if p + ".bias" in w.tensors else (None, None)
            self.ff_views[block] = tuple(zip(weight, bias))
        value, gate = self.ff_views[block]
        return F.linear(x, *value) * F.gelu(F.linear(x, *gate))

    def cross_residual(self, infer, weights, block, x, context, heads):
        name = block + ".attn2"
        if name not in self.kv:
            # Keep both rows for the GEMMs to preserve 910B2C BF16 rounding.
            self.kv[name] = tuple(t[1:] for t in infer.project_kv(weights, name, context, heads))
        return super().cross_residual(infer, weights, block, x, context, heads)
