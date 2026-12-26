# Modified for LightX2V inference from Tencent HY-Motion-1.0; see LICENSE.txt.
from __future__ import annotations

import torch
from einops import rearrange
from torch import Tensor

from lightx2v.common.ops.attn.torch_sdpa import TorchSDPAWeight
from lightx2v.common.transformer_infer.transformer_infer import BaseTransformerInfer

from ..weights.hymotion_mmdit import MMDoubleStreamBlock
from .encoders import apply_layers, apply_mlp, final_layer, modulate, timestep_embedding
from .positional_encoding import apply_rotary_emb
from .token_refiner import refine_text

attention = TorchSDPAWeight()


def joint_qk(motion_q, motion_k, text_q, text_k):
    return torch.cat((motion_q, text_q), dim=1), torch.cat((motion_k, text_k), dim=1)


def motion_rope(rotary, motion_q, motion_k, text_q, text_k):
    motion_q, motion_k = apply_rotary_emb(rotary, motion_q, motion_k)
    return joint_qk(motion_q, motion_k, text_q, text_k)


def joint_rope(rotary, motion_q, motion_k, text_q, text_k):
    q, k = joint_qk(motion_q, motion_k, text_q, text_k)
    return apply_rotary_emb(rotary, q, k)


def infer_double_stream_block(weights, apply_rope, motion_feat: Tensor, text_feat: Tensor, adapter: Tensor, attn_mask: Tensor) -> tuple[Tensor, Tensor]:
    motion_shift_msa, motion_scale_msa, motion_gate_msa, motion_shift_mlp, motion_scale_mlp, motion_gate_mlp = (weights.motion_mod.linear(weights.motion_mod.act(adapter))).chunk(6, dim=-1)
    text_shift_msa, text_scale_msa, text_gate_msa, text_shift_mlp, text_scale_mlp, text_gate_mlp = (weights.text_mod.linear(weights.text_mod.act(adapter))).chunk(6, dim=-1)
    motion_modulated = weights.motion_norm1(motion_feat)
    motion_modulated = modulate(motion_modulated, shift=motion_shift_msa, scale=motion_scale_msa)
    motion_qkv = weights.motion_qkv(motion_modulated)
    motion_q, motion_k, motion_v = rearrange(motion_qkv, "B L (K H D) -> K B L H D", K=3, H=weights.num_heads)
    motion_q = weights.motion_q_norm(motion_q).to(motion_v)
    motion_k = weights.motion_k_norm(motion_k).to(motion_v)
    text_modulated = weights.text_norm1(text_feat)
    text_modulated = modulate(text_modulated, shift=text_shift_msa, scale=text_scale_msa)
    text_qkv = weights.text_qkv(text_modulated)
    text_q, text_k, text_v = rearrange(text_qkv, "B L (K H D) -> K B L H D", K=3, H=weights.num_heads)
    text_q = weights.text_q_norm(text_q).to(text_v)
    text_k = weights.text_k_norm(text_k).to(text_v)
    q, k = apply_rope(weights.rotary_emb, motion_q, motion_k, text_q, text_k)
    v = torch.cat((motion_v, text_v), dim=1)
    motion_len = motion_feat.shape[1]
    attn_output = attention.apply(q, k, v, attn_mask=attn_mask).reshape(q.shape[0], q.shape[1], -1)
    motion_attn_output, text_attn_output = (attn_output[:, :motion_len, ...], attn_output[:, motion_len:, ...])
    motion_feat = motion_feat + (weights.motion_out_proj(motion_attn_output) * motion_gate_msa)
    motion_feat = motion_feat + (apply_mlp(weights.motion_mlp, modulate(weights.motion_norm2(motion_feat), shift=motion_shift_mlp, scale=motion_scale_mlp)) * motion_gate_mlp)
    text_feat = text_feat + (weights.text_out_proj(text_attn_output) * text_gate_msa)
    text_feat = text_feat + (apply_mlp(weights.text_mlp, modulate(weights.text_norm2(text_feat), shift=text_shift_mlp, scale=text_scale_mlp)) * text_gate_mlp)
    return (motion_feat, text_feat)


def infer_single_stream_block(weights, apply_rope, x: Tensor, split_len: int, adapter: Tensor, attn_mask: Tensor) -> Tensor:
    shift_msa, scale_msa, gate_msa = (weights.modulation.linear(weights.modulation.act(adapter))).chunk(3, dim=-1)
    x_modulated = modulate(weights.norm(x), shift_msa, scale_msa)
    qkv, mlp_hidden = torch.split(weights.linear1(x_modulated), [3 * weights.feat_dim, weights.mlp_hidden_dim], dim=-1)
    q, k, v = rearrange(qkv, "B L (K H D) -> K B L H D", K=3, H=weights.num_heads)
    q = weights.q_norm(q).to(v)
    k = weights.k_norm(k).to(v)
    q1, q2 = (q[:, :split_len, ...], q[:, split_len:, ...])
    k1, k2 = (k[:, :split_len, ...], k[:, split_len:, ...])
    q, k = apply_rope(weights.rotary_emb, q1, k1, q2, k2)
    attn_output = attention.apply(q, k, v, attn_mask=attn_mask).reshape(q.shape[0], q.shape[1], -1)
    output = weights.linear2(torch.cat((attn_output, weights.mlp_act(mlp_hidden)), 2))
    return x + (output * gate_msa)


class HYMotionTransformerInfer(BaseTransformerInfer):
    def __init__(self, config, weights):
        self.apply_rope = motion_rope if weights.apply_rope_to_single_branch else joint_rope
        self.init_compile(config)

    def get_compile_block_key(self, block_idx, block):
        # Offloaded layers share one slot per block type.
        return id(block)

    def infer_block(self, block, *args):
        if isinstance(block, MMDoubleStreamBlock):
            return infer_double_stream_block(block, *args)
        return infer_single_stream_block(block, *args)

    def infer(self, weights, x: Tensor, ctxt_input: Tensor, vtxt_input: Tensor, timesteps: Tensor, attn_mask: Tensor, ctxt_mask_temporal: Tensor) -> Tensor:
        motion, text, adapter = self.prepare(weights, x, ctxt_input, vtxt_input, timesteps, ctxt_mask_temporal)
        features = self.run_blocks(weights, motion, text, adapter, attn_mask, self.apply_rope)
        return final_layer(weights.final_layer, features[:, : motion.shape[1]], adapter)

    def prepare(self, weights, x, ctxt_input, vtxt_input, timesteps, ctxt_mask_temporal):
        motion_feat = weights.input_encoder(x)
        timestep_feat = timestep_embedding(weights.timestep_encoder, timesteps)
        vtxt_feat = apply_layers(weights.vtxt_encoder.linears, vtxt_input.to(motion_feat.dtype))
        adapter = timestep_feat + vtxt_feat
        ctxt_feat = weights.ctxt_encoder(ctxt_input.to(motion_feat.dtype))
        ctxt_feat = refine_text(weights.text_refiner, x=ctxt_feat, t=timesteps, mask=ctxt_mask_temporal)
        return motion_feat, ctxt_feat, adapter

    def run_blocks(self, weights, motion_feat, ctxt_feat, adapter, attn_mask, apply_rope):
        for index, block in enumerate(weights.double_blocks):
            motion_feat, ctxt_feat = self.run_block(index, block, apply_rope, motion_feat, ctxt_feat, adapter, attn_mask)
        split_len = motion_feat.shape[1]
        x = torch.cat((motion_feat, ctxt_feat), 1)
        for index, block in enumerate(weights.single_blocks, start=weights.mm_double_blocks_layers):
            x = self.run_block(index, block, apply_rope, x, split_len, adapter, attn_mask)
        return x
