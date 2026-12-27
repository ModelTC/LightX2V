# SPDX-License-Identifier: Apache-2.0
"""Block-sparse SageAttention 2 backend for MAGI-2 on H100."""

import torch

from ..sage_attn2 import is_supported
from ..sage_attn2.sm90 import prepare
from .selector import select_blocks
from .sm90 import launch_sparse


def sage_attn2_sparse(q, k, v, sinks, used, softmax_scale, *, sparsity=0.8):
    """Compute attention over a fixed budget of KV blocks per query tile after SP exchange."""
    if not (0 < used <= min(q.shape[0], 1_048_576)) or not is_supported(q, k, v, sinks):
        raise ValueError("Sparse Sage2 requires 1–1048576 valid tokens, a 132-SM Hopper GPU and contiguous BF16 MAGI-2 Q/K/V with 8 query heads, 1 KV head, head dim 128 and sinks")
    x, y, z = q[None, :used], k[None, :used], v[None, :used]
    km = y.mean(dim=1, keepdim=True)
    ids = select_blocks(x, y, sparsity, sm_scale=softmax_scale, km=km)
    state = prepare(x, y, z, softmax_scale, sinks.reshape(-1), km=km)
    out = torch.empty_like(q)
    launch_sparse(state, ids, out[:used])
    out[used:].zero_()
    return out
