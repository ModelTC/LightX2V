# Modified for LightX2V inference from Tencent HY-Motion-1.0; see LICENSE.txt.
from __future__ import annotations

from torch import Tensor


def apply_rotary_emb(weights, xq: Tensor, xk: Tensor) -> tuple[Tensor, Tensor]:
    length = xq.shape[1]
    freqs = (weights.cos[None, :length, None, :], weights.sin[None, :length, None, :])
    return weights.rope.apply(xq, xk, freqs)
