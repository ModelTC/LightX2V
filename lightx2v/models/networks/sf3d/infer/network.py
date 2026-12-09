# Adapted from Stability AI Stable Fast 3D; see LICENSE.md and THIRD_PARTY_LICENSES.txt.
from __future__ import annotations

import torch
from einops import rearrange
from jaxtyping import Float
from torch import Tensor

from .geometry import normalize


def infer_upsample(weights, triplanes: Float[Tensor, "B 3 Ci Hp Wp"]) -> Float[Tensor, "B 3 Co Hp2 Wp2"]:
    return rearrange(weights.upsample(rearrange(triplanes, "B Np Ci Hp Wp -> (B Np) Ci Hp Wp", Np=3)), "(B Np) Co Hp Wp -> B Np Co Hp Wp", Np=3)


def infer_material(weights, x, include: Optional[List] = None, exclude: Optional[List] = None):
    if include is not None and exclude is not None:
        raise ValueError("Cannot specify both include and exclude.")
    if include is not None:
        heads = [h for h in weights.cfg.heads if h.name in include]
    elif exclude is not None:
        heads = [h for h in weights.cfg.heads if h.name not in exclude]
    else:
        heads = weights.cfg.heads
    out = {head.name: get_activation(head.output_activation)(weights.heads[head.name](x) + head.out_bias) for head in heads}
    return out


def get_activation(name) -> Callable:
    if name is None:
        return lambda x: x
    if name == "none" or name == "linear" or name == "identity":
        return lambda x: x
    elif name == "lin2srgb":
        return lambda x: torch.where(x > 0.0031308, torch.pow(torch.clamp(x, min=0.0031308), 1.0 / 2.4) * 1.055 - 0.055, 12.92 * x).clamp(0.0, 1.0)
    elif name == "exp":
        return lambda x: torch.exp(x)
    elif name == "shifted_exp":
        return lambda x: torch.exp(x - 1.0)
    elif name == "trunc_exp":
        return torch.exp
    elif name == "shifted_trunc_exp":
        return lambda x: torch.exp((x - 1.0).float())
    elif name == "sigmoid":
        return lambda x: torch.sigmoid(x)
    elif name == "tanh":
        return lambda x: torch.tanh(x)
    elif name == "shifted_softplus":
        return lambda x: F.softplus(x - 1.0)
    elif name == "scale_-11_01":
        return lambda x: x * 0.5 + 0.5
    elif name == "negative":
        return lambda x: -x
    elif name == "normalize_channel_last":
        return lambda x: normalize(x)
    elif name == "normalize_channel_first":
        return lambda x: normalize(x, dim=1)
    else:
        try:
            return getattr(F, name)
        except AttributeError:
            raise ValueError(f"Unknown activation function: {name}")
