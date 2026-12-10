# Modified for LightX2V inference from Tencent HY-Motion-1.0; see LICENSE.txt.
from __future__ import annotations

import torch
from einops import rearrange
from torch import Tensor

from lightx2v.common.ops.attn.torch_sdpa import TorchSDPAWeight

from .encoders import apply_layers, apply_mlp, timestep_embedding

attention = TorchSDPAWeight()


def infer_token_refiner_block(weights, x: Tensor, c: Tensor, attn_mask: Tensor | None = None) -> Tensor:
    gate_msa, gate_mlp = (weights.adaLN_modulation.linear(weights.adaLN_modulation.act(c))).chunk(2, dim=-1)
    norm_x = weights.norm1(x)
    qkv = weights.self_attn_qkv(norm_x)
    q, k, v = rearrange(qkv, "B L (K H D) -> K B L H D", K=3, H=weights.num_heads)
    q = weights.self_attn_q_norm(q).to(v)
    k = weights.self_attn_k_norm(k).to(v)
    attn = attention.apply(q, k, v, attn_mask=attn_mask).reshape(q.shape[0], q.shape[1], -1)
    x = x + (weights.self_attn_proj(attn) * gate_msa)
    x = x + (apply_mlp(weights.mlp, weights.norm2(x)) * gate_mlp)
    return x


def refine_tokens(weights, x: Tensor, c: Tensor, mask: Tensor | None = None) -> Tensor:
    self_attn_mask = None
    if mask is not None:
        batch_size = mask.shape[0]
        seq_len = mask.shape[1]
        mask = mask.to(x.device)
        self_attn_mask_1 = mask.view(batch_size, 1, 1, seq_len).repeat(1, 1, seq_len, 1)
        self_attn_mask_2 = self_attn_mask_1.transpose(2, 3)
        self_attn_mask = (self_attn_mask_1 & self_attn_mask_2).bool()
        L = self_attn_mask.size(-1)
        diag = torch.eye(L, dtype=torch.bool, device=self_attn_mask.device).view(1, 1, L, L)
        all_false = ~self_attn_mask.any(dim=-1, keepdim=False)
        all_false = all_false.unsqueeze(-1).expand(-1, -1, -1, L)
        self_attn_mask = torch.where(all_false, diag.expand_as(self_attn_mask), self_attn_mask)
    if self_attn_mask is not None:
        self_attn_mask = torch.where(self_attn_mask, torch.zeros_like(self_attn_mask, dtype=torch.float), torch.full_like(self_attn_mask, float("-inf"), dtype=torch.float))
    for block in weights.blocks:
        x = infer_token_refiner_block(block, x, c, self_attn_mask)
    return x


def refine_text(weights, x: Tensor, t: Tensor, mask: Tensor | None = None) -> Tensor:
    timestep_aware_representations = timestep_embedding(weights.timestep_encoder, t)
    if mask is None:
        context_aware_representations = x.mean(dim=1)
    else:
        mask_float = mask.float().unsqueeze(-1)
        denom = mask_float.sum(dim=1).clamp_min(1e-06)
        context_aware_representations = (x * mask_float).sum(dim=1) / denom
    context_aware_representations = apply_layers(weights.context_encoder.linears, context_aware_representations).unsqueeze(1)
    c = timestep_aware_representations + context_aware_representations
    x = weights.input_embedder(x)
    x = refine_tokens(weights.individual_token_refiner, x, c, mask)
    return x
