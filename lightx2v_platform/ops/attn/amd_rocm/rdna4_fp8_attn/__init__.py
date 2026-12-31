"""FP8 self-attention for long sequences on RDNA4. Select with ``attn_type=rdna4_fp8_attn``."""

from functools import cache

import torch
import torch.nn.functional as F
from loguru import logger

from lightx2v_platform.ops.attn.template import AttnWeightTemplate
from lightx2v_platform.registry_factory import PLATFORM_ATTN_WEIGHT_REGISTER

from .kernel import HEAD_DIM, fp8_attention

# With 56 heads on gfx1201, FP8 is as fast as bf16 attention at 2048 tokens and 1.6 times as fast at 4096.
_MIN_TOKENS = 2048


@cache
def _warn_unsupported(shapes, dtypes):
    logger.warning(f"rdna4_fp8_attn needs bf16 Q, K and V of the same shape [tokens, heads, {HEAD_DIM}]; using torch SDPA for {shapes}, {dtypes}")


@PLATFORM_ATTN_WEIGHT_REGISTER("rdna4_fp8_attn")
class Rdna4Fp8AttnWeight(AttnWeightTemplate):
    """Lossy, non-causal attention. Short sequences, such as the text refiner of MiniMax-H3, use torch SDPA."""

    cu_seqlens_on_device = False

    def __init__(self):
        self.config = {}

    @torch.compiler.disable
    def apply(self, q, k, v, cu_seqlens_q=None, cu_seqlens_kv=None, causal=False, attn_mask=None, softmax_scale=None, **kwargs):
        if causal or attn_mask is not None:
            raise ValueError("rdna4_fp8_attn supports neither causal attention nor masks")
        if any(cu is not None and cu.numel() != 2 for cu in (cu_seqlens_q, cu_seqlens_kv)):
            raise ValueError("rdna4_fp8_attn takes one packed sequence per call")
        if q.ndim == 4:
            return torch.cat([self._attend(*qkv, softmax_scale) for qkv in zip(q, k, v)])
        return self._attend(q, k, v, softmax_scale)

    @staticmethod
    def _attend(q, k, v, softmax_scale):
        if q.shape[0] >= _MIN_TOKENS:
            if q.shape == k.shape == v.shape and q.shape[-1] == HEAD_DIM and all(t.dtype == torch.bfloat16 and t.stride(-1) == 1 for t in (q, k, v)):
                return fp8_attention(q, k, v, softmax_scale).flatten(1)
            _warn_unsupported(tuple(tuple(t.shape) for t in (q, k, v)), tuple(t.dtype for t in (q, k, v)))
        q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
        return F.scaled_dot_product_attention(q, k, v, scale=softmax_scale).squeeze(0).transpose(0, 1).flatten(1)
