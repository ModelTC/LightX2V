# Adapted from Stability AI Stable Fast 3D; see LICENSE.md and THIRD_PARTY_LICENSES.txt.
from __future__ import annotations

import torch
import torch.nn.functional as F

from lightx2v.common.ops.attn.torch_sdpa import TorchSDPAWeight

attention = TorchSDPAWeight()


def infer_geglu(weights, hidden_states):
    hidden_states, gate = weights.proj(hidden_states).chunk(2, dim=-1)
    return hidden_states * F.gelu(gate)


def infer_cross_attention(weights, x_q, x_kv):
    B, N_q, C = x_q.shape
    B, N_kv, _ = x_kv.shape
    q = weights.wq(x_q).reshape(B, N_q, weights.num_heads, C // weights.num_heads)
    k = weights.wk(x_kv).reshape(B, N_kv, weights.num_heads, C // weights.num_heads)
    v = weights.wv(x_kv).reshape(B, N_kv, weights.num_heads, C // weights.num_heads)
    x = attention.apply(q, k, v).reshape(B, N_q, C)
    x = weights.proj(x)
    x = weights.proj_drop(x)
    return x


def infer_feed_forward(weights, x: torch.Tensor) -> torch.Tensor:
    x = infer_geglu(weights.net[0], x)
    for module in weights.net[1:]:
        x = module(x)
    return x


def infer_basic_block(weights, z, x):
    z_norm = weights.norm1(z)
    z = z + infer_cross_attention(weights.attn1, z_norm, z_norm)
    z_norm = weights.norm2(z)
    z = z + infer_cross_attention(weights.attn2, z_norm, x if x is not None else z_norm)
    z_norm = weights.norm3(z)
    z = z + infer_feed_forward(weights.ff, z_norm)
    return z


def infer_fuse_block(weights, z, x):
    z = z + infer_cross_attention(weights.attn, weights.norm_z1(z), weights.norm_x(x) if weights.norm_x_input else x)
    z = z + infer_feed_forward(weights.ff, weights.norm_z2(z))
    return z


def infer_two_stream_block(weights, latent, input, cross_input):
    latent = infer_fuse_block(weights.fuse_block_in, latent, input)
    for block in weights.transformer_block:
        latent = infer_basic_block(block, latent, cross_input)
    input = infer_fuse_block(weights.fuse_block_out, input, latent)
    return (latent, input)


def infer_transformer(weights, hidden_states, encoder_hidden_states):
    if weights.cfg.norm_num_groups > 0:
        triplane_tokens = weights.norm_triplane(hidden_states)
        triplane_tokens = triplane_tokens.permute(0, 2, 1)
    else:
        triplane_tokens = weights.norm_triplane(hidden_states.permute(0, 2, 1))
    triplane_tokens = weights.proj_triplane(triplane_tokens)
    if weights.mix_latent:
        image_tokens = weights.norm_image(encoder_hidden_states)
        image_tokens = weights.proj_image(image_tokens)
    init_latents = weights.latent_init.expand(hidden_states.shape[0], -1, -1)
    init_latents = weights.norm_latent(init_latents)
    init_latents = weights.proj_latent(init_latents)
    if weights.mix_latent:
        latent_tokens = torch.cat([image_tokens, init_latents], dim=1)
    else:
        latent_tokens = init_latents
    for block in weights.main_blocks:
        latent_tokens, triplane_tokens = infer_two_stream_block(block, latent_tokens, triplane_tokens, encoder_hidden_states)
    triplane_tokens = weights.proj_out(triplane_tokens).permute(0, 2, 1).contiguous()
    triplane_tokens = triplane_tokens + hidden_states
    return triplane_tokens
