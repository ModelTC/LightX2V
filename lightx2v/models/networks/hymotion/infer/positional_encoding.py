# Modified for LightX2V inference from Tencent HY-Motion-1.0; see LICENSE.txt.
from __future__ import annotations

import torch
from torch import Tensor


def apply_rotary_emb(weights, xq: Tensor, xk: Tensor) -> tuple[Tensor, Tensor]:
    from lightx2v.utils.registry_factory import ROPE_REGISTER

    if not hasattr(weights, "_registered_rope"):
        weights._registered_rope = ROPE_REGISTER["torch_real_rope" if isinstance(weights.freqs_cis, tuple) else "torch_complex_rope"](layout="interleaved", compute_dtype=torch.float32)
    length = xq.shape[1]
    if isinstance(weights.freqs_cis, tuple):
        freqs = tuple(t[:length].to(xq.device)[None, :, None, :] for t in weights.freqs_cis)
    else:
        freqs = weights.freqs_cis[:length].to(xq.device)[None, :, None, :]
    return weights._registered_rope.apply(xq, xk, freqs)
