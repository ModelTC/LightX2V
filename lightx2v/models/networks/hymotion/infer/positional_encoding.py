# Source port; attribution and licensing: see LICENSE.txt in the model directory.
from __future__ import annotations

import torch
from torch import Tensor


def RotaryEmbedding_apply_rotary_emb(self, xq: Tensor, xk: Tensor) -> tuple[Tensor, Tensor]:
    from lightx2v.utils.registry_factory import ROPE_REGISTER

    if not hasattr(self, "_registered_rope"):
        self._registered_rope = ROPE_REGISTER["torch_real_rope" if isinstance(self.freqs_cis, tuple) else "torch_complex_rope"](layout="interleaved", compute_dtype=torch.float32)
    length = xq.shape[1]
    if isinstance(self.freqs_cis, tuple):
        freqs = tuple(t[:length].to(xq.device)[None, :, None, :] for t in self.freqs_cis)
    else:
        freqs = self.freqs_cis[:length].to(xq.device)[None, :, None, :]
    return self._registered_rope.apply(xq, xk, freqs)
