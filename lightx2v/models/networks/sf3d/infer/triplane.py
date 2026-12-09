# Adapted from Stability AI Stable Fast 3D; see LICENSE.md and THIRD_PARTY_LICENSES.txt.
from __future__ import annotations

from einops import rearrange, repeat
from jaxtyping import Float
from torch import Tensor


def embed_triplane(weights, batch_size: int) -> Float[Tensor, "B Ct Nt"]:
    return rearrange(repeat(weights.embeddings, "Np Ct Hp Wp -> B Np Ct Hp Wp", B=batch_size), "B Np Ct Hp Wp -> B Ct (Np Hp Wp)")


def detokenize_triplane(weights, tokens: Float[Tensor, "B Ct Nt"]) -> Float[Tensor, "B 3 Ct Hp Wp"]:
    _batch_size, Ct, Nt = tokens.shape
    assert Nt == weights.cfg.plane_size**2 * 3
    assert Ct == weights.cfg.num_channels
    return rearrange(tokens, "B Ct (Np Hp Wp) -> B Np Ct Hp Wp", Np=3, Hp=weights.cfg.plane_size, Wp=weights.cfg.plane_size)
