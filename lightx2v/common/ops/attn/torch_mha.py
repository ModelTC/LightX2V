import torch
import torch.nn.functional as F

from lightx2v.utils.registry_factory import ATTN_WEIGHT_REGISTER

from .template import AttnWeightTemplate


@ATTN_WEIGHT_REGISTER("torch_mha")
class TorchMHAWeight(AttnWeightTemplate):
    """Packed, batch-first MHA with PyTorch's native and functional paths."""

    def __init__(self, embed_dim, num_heads):
        self.config = {}
        self.embed_dim = embed_dim
        self.num_heads = num_heads

    def apply(self, query, in_proj_weight, in_proj_bias, out_proj_weight, out_proj_bias, context=None, attn_mask=None):
        if context is None and torch.backends.mha.get_fastpath_enabled() and not torch.is_autocast_enabled() and query.dtype == in_proj_weight.dtype:
            return torch._native_multi_head_attention(query, query, query, self.embed_dim, self.num_heads, in_proj_weight, in_proj_bias, out_proj_weight, out_proj_bias, attn_mask, True, True, None)[0]
        q = query.transpose(1, 0)
        k = v = q if context is None else context.transpose(1, 0)
        output, _ = F.multi_head_attention_forward(
            q, k, v, self.embed_dim, self.num_heads, in_proj_weight, in_proj_bias, None, None, False, 0.0, out_proj_weight, out_proj_bias, training=False, attn_mask=attn_mask
        )
        return output.transpose(1, 0)
