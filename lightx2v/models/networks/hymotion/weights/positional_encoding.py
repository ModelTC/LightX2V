# Modified for LightX2V inference from Tencent HY-Motion-1.0; see LICENSE.txt.

import torch
from torch import nn

from lightx2v.utils.registry_factory import ROPE_REGISTER


class RotaryEmbedding(nn.Module):
    """Shared real-valued RoPE tables for all motion and joint attention blocks."""

    def __init__(self, num_feats: int, max_seq_len: int = 5000):
        super().__init__()
        if num_feats % 2:
            raise ValueError("Rotary embeddings require an even head dimension")
        self.rope = ROPE_REGISTER["torch_real_rope"](layout="interleaved", compute_dtype=torch.float32)
        dims = torch.arange(0, num_feats, 2, dtype=torch.float32)
        freqs = torch.outer(torch.arange(max_seq_len, dtype=torch.float32), 1.0 / (10000 ** (dims / num_feats)))
        self.register_buffer("cos", freqs.cos().repeat_interleave(2, dim=1), persistent=False)
        self.register_buffer("sin", freqs.sin().repeat_interleave(2, dim=1), persistent=False)
