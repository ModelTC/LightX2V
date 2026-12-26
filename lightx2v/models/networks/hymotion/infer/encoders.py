# Modified for LightX2V inference from Tencent HY-Motion-1.0; see LICENSE.txt.
"""Feature encoding and modulation using explicitly supplied checkpoint weights."""

import torch
from torch import Tensor

from lightx2v.models.networks.worldmirror.models.layers.mlp import Mlp

# Reuse the existing MLP operation order with the weight-only container.
apply_mlp = Mlp.forward


def apply_layers(layers, x):
    for layer in layers:
        x = layer(x)
    return x


def timestep_embedding(weights, timesteps):
    phases = (timesteps * weights.time_factor)[:, None].float() * weights.frequencies[None]
    embedding = torch.cat((phases.cos(), phases.sin()), dim=-1)
    return apply_layers(weights.blocks, embedding).unsqueeze(1)


def final_layer(weights, x, adapter):
    shift, scale = (weights.adaLN_modulation.linear(weights.adaLN_modulation.act(adapter))).chunk(2, dim=-1)
    return weights.linear(modulate(weights.norm_final(x), shift=shift, scale=scale))


def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    return x * (1 + scale) + shift
