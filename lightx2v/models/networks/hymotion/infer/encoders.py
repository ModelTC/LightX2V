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
    embedding = sinusoidal_embedding(timesteps, weights.embedding_dim, time_factor=weights.time_factor)
    return apply_layers(weights.blocks, embedding).unsqueeze(1)


def final_layer(weights, x, adapter):
    shift, scale = (weights.adaLN_modulation.linear(weights.adaLN_modulation.act(adapter))).chunk(2, dim=-1)
    return weights.linear(modulate(weights.norm_final(x), shift=shift, scale=scale))


def sinusoidal_embedding(timesteps: Tensor, embedding_dim: int, temperature: float = 10000.0, time_factor: float = 1.0) -> Tensor:
    timesteps = timesteps * time_factor
    half = embedding_dim // 2
    freqs = torch.exp(-torch.log(torch.tensor(temperature)) * torch.arange(start=0, end=half, dtype=torch.float) / half).to(device=timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if embedding_dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    return x * (1 + scale) + shift
