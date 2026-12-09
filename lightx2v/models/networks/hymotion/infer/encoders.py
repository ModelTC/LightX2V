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


def modulation(weights, x):
    return weights.linear(weights.act(x))


def timestep_embedding(weights, timesteps):
    embedding = sinusoidal_embedding(timesteps, weights.embedding_dim, time_factor=weights.time_factor)
    return apply_layers(weights.blocks, embedding).unsqueeze(1)


def final_layer(weights, x, adapter):
    shift, scale = modulation(weights.adaLN_modulation, adapter).chunk(2, dim=-1)
    return weights.linear(modulate(weights.norm_final(x), shift=shift, scale=scale))


def sinusoidal_embedding(timesteps: Tensor, embedding_dim: int, temperature: float = 10000.0, time_factor: float = 1.0) -> Tensor:
    assert len(timesteps.shape) == 1, "Timesteps should be a 1d-array"
    timesteps = timesteps * time_factor
    half = embedding_dim // 2
    freqs = torch.exp(-torch.log(torch.tensor(temperature)) * torch.arange(start=0, end=half, dtype=torch.float) / half).to(device=timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if embedding_dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


def modulate(x: Tensor, shift: Tensor | None = None, scale: Tensor | None = None) -> Tensor:
    if shift is not None and scale is not None:
        assert len(x.shape) == len(shift.shape) == len(scale.shape), (
            f"x, shift, scale must have the same number of dimensions, but got x.shape: {x.shape}, shift.shape: {shift.shape} and scale.shape: {scale.shape}"
        )
    if shift is not None and scale is not None:
        return x * (1 + scale) + shift
    elif shift is not None:
        return x + shift
    elif scale is not None:
        return x * (1 + scale)
    else:
        return x


def apply_gate(x: Tensor, gate: Tensor | None = None, tanh: bool = False) -> Tensor:
    if gate is not None:
        assert len(x.shape) == len(gate.shape), f"x, gate must have the same number of dimensions, but got {x.shape} and {gate.shape}"
    if gate is None:
        return x
    if tanh:
        return x * gate.tanh()
    else:
        return x * gate
