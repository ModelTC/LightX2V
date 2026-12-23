# Modified for LightX2V inference from Tencent HY-Motion-1.0; see LICENSE.txt.
from __future__ import annotations

from torch import Tensor


def apply_rotary_emb(weights, xq: Tensor, xk: Tensor) -> tuple[Tensor, Tensor]:
    length = xq.shape[1]
    if isinstance(weights.freqs_cis, tuple):
        freqs = tuple(t[:length].to(xq.device)[None, :, None, :] for t in weights.freqs_cis)
    else:
        freqs = weights.freqs_cis[:length].to(xq.device)[None, :, None, :]
    return weights.rope.apply(xq, xk, freqs)
