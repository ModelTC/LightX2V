# Adapted from Stability AI Stable Fast 3D; see LICENSE.md and THIRD_PARTY_LICENSES.txt.
from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float
from sf3d.models.utils import normalize
from torch import Tensor


def infer_upsample(weights, triplanes: Float[Tensor, "B 3 Ci Hp Wp"]) -> Float[Tensor, "B 3 Co Hp2 Wp2"]:
    return rearrange(weights.upsample(rearrange(triplanes, "B Np Ci Hp Wp -> (B Np) Ci Hp Wp", Np=3)), "(B Np) Co Hp Wp -> B Np Co Hp Wp", Np=3)


def infer_material(weights, x, names):
    return {h.name: get_activation(h.output_activation)(weights.heads[h.name](x) + h.out_bias) for h in weights.cfg.heads if h.name in names}


def _linear_to_srgb(x):
    return torch.where(x > 0.0031308, x.clamp_min(0.0031308).pow(1 / 2.4) * 1.055 - 0.055, 12.92 * x).clamp(0, 1)


_OUTPUT_ACTIVATIONS = {
    "none": torch.nn.Identity(),
    "linear": torch.nn.Identity(),
    "identity": torch.nn.Identity(),
    "lin2srgb": _linear_to_srgb,
    "exp": torch.exp,
    "shifted_exp": lambda x: torch.exp(x - 1),
    "trunc_exp": torch.exp,
    "shifted_trunc_exp": lambda x: torch.exp((x - 1).float()),
    "sigmoid": torch.sigmoid,
    "tanh": torch.tanh,
    "shifted_softplus": lambda x: F.softplus(x - 1),
    "scale_-11_01": lambda x: x * 0.5 + 0.5,
    "negative": torch.neg,
    "normalize_channel_last": normalize,
    "normalize_channel_first": lambda x: normalize(x, dim=1),
}


def get_activation(name):
    key = "none" if name is None else name.lower()
    if key in _OUTPUT_ACTIVATIONS:
        return _OUTPUT_ACTIVATIONS[key]
    return getattr(F, key)
