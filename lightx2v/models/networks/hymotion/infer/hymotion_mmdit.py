# Modified for LightX2V inference from Tencent HY-Motion-1.0; see LICENSE.txt.
from __future__ import annotations

import torch
from einops import rearrange
from torch import Tensor

from .attention import attention
from .encoders import apply_gate, apply_layers, apply_mlp, final_layer, modulate, modulation, timestep_embedding
from .positional_encoding import apply_rotary_emb
from .token_refiner import refine_text


def infer_double_stream_block(weights, motion_feat: Tensor, text_feat: Tensor, adapter: Tensor, attn_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
    motion_shift_msa, motion_scale_msa, motion_gate_msa, motion_shift_mlp, motion_scale_mlp, motion_gate_mlp = modulation(weights.motion_mod, adapter).chunk(6, dim=-1)
    text_shift_msa, text_scale_msa, text_gate_msa, text_shift_mlp, text_scale_mlp, text_gate_mlp = modulation(weights.text_mod, adapter).chunk(6, dim=-1)
    motion_modulated = weights.motion_norm1(motion_feat)
    motion_modulated = modulate(motion_modulated, shift=motion_shift_msa, scale=motion_scale_msa)
    motion_qkv = weights.motion_qkv(motion_modulated)
    motion_q, motion_k, motion_v = rearrange(motion_qkv, "B L (K H D) -> K B L H D", K=3, H=weights.num_heads)
    motion_q = weights.motion_q_norm(motion_q).to(motion_v)
    motion_k = weights.motion_k_norm(motion_k).to(motion_v)
    if weights.apply_rope_to_single_branch:
        motion_q, motion_k = apply_rotary_emb(weights.rotary_emb, motion_q, motion_k)
    text_modulated = weights.text_norm1(text_feat)
    text_modulated = modulate(text_modulated, shift=text_shift_msa, scale=text_scale_msa)
    text_qkv = weights.text_qkv(text_modulated)
    text_q, text_k, text_v = rearrange(text_qkv, "B L (K H D) -> K B L H D", K=3, H=weights.num_heads)
    text_q = weights.text_q_norm(text_q).to(text_v)
    text_k = weights.text_k_norm(text_k).to(text_v)
    q = torch.cat((motion_q, text_q), dim=1)
    k = torch.cat((motion_k, text_k), dim=1)
    v = torch.cat((motion_v, text_v), dim=1)
    if not weights.apply_rope_to_single_branch:
        q, k = apply_rotary_emb(weights.rotary_emb, q, k)
    motion_len = motion_feat.shape[1]
    attn_output = attention(q, k, v, attn_mask=attn_mask)
    motion_attn_output, text_attn_output = (attn_output[:, :motion_len, ...], attn_output[:, motion_len:, ...])
    motion_feat = motion_feat + apply_gate(weights.motion_out_proj(motion_attn_output), gate=motion_gate_msa)
    motion_feat = motion_feat + apply_gate(apply_mlp(weights.motion_mlp, modulate(weights.motion_norm2(motion_feat), shift=motion_shift_mlp, scale=motion_scale_mlp)), gate=motion_gate_mlp)
    text_feat = text_feat + apply_gate(weights.text_out_proj(text_attn_output), gate=text_gate_msa)
    text_feat = text_feat + apply_gate(apply_mlp(weights.text_mlp, modulate(weights.text_norm2(text_feat), shift=text_shift_mlp, scale=text_scale_mlp)), gate=text_gate_mlp)
    return (motion_feat, text_feat)


def infer_single_stream_block(weights, x: Tensor, split_len: int, adapter: Tensor, attn_mask: Tensor | None = None) -> Tensor:
    shift_msa, scale_msa, gate_msa = modulation(weights.modulation, adapter).chunk(3, dim=-1)
    x_modulated = modulate(weights.norm(x), shift_msa, scale_msa)
    qkv, mlp_hidden = torch.split(weights.linear1(x_modulated), [3 * weights.feat_dim, weights.mlp_hidden_dim], dim=-1)
    q, k, v = rearrange(qkv, "B L (K H D) -> K B L H D", K=3, H=weights.num_heads)
    q = weights.q_norm(q).to(v)
    k = weights.k_norm(k).to(v)
    q1, q2 = (q[:, :split_len, ...], q[:, split_len:, ...])
    k1, k2 = (k[:, :split_len, ...], k[:, split_len:, ...])
    if weights.apply_rope_to_single_branch:
        q1, k1 = apply_rotary_emb(weights.rotary_emb, q1, k1)
    q = torch.cat((q1, q2), dim=1)
    k = torch.cat((k1, k2), dim=1)
    if not weights.apply_rope_to_single_branch:
        q, k = apply_rotary_emb(weights.rotary_emb, q, k)
    attn_output = attention(q, k, v, attn_mask=attn_mask)
    output = weights.linear2(torch.cat((attn_output, weights.mlp_act(mlp_hidden)), 2))
    return x + apply_gate(output, gate=gate_msa)


def infer_transformer(weights, x: Tensor, ctxt_input: Tensor, vtxt_input: Tensor, timesteps: Tensor, x_mask_temporal: Tensor, ctxt_mask_temporal: Tensor, **kwargs) -> Tensor:
    device = x.device
    motion_feat = weights.input_encoder(x)
    if weights.with_long_skip_connection:
        origin_feat = motion_feat
    if weights.insert_start_token:
        start_token = weights.start_token.to(motion_feat.dtype)[None].repeat(motion_feat.shape[0], 1, 1)
        motion_feat = torch.cat((start_token, motion_feat), dim=1)
        x_mask_temporal = torch.cat([torch.ones_like(x_mask_temporal[:, :1], dtype=torch.bool), x_mask_temporal], dim=1)
    timestep_feat = timestep_embedding(weights.timestep_encoder, timesteps)
    vtxt_feat = apply_layers(weights.vtxt_encoder.linears, vtxt_input.to(motion_feat.dtype))
    adapter = timestep_feat + vtxt_feat
    motion_key_padding_mask = canonical_mask(x_mask_temporal).to(device)
    ctxt_key_padding_mask = canonical_mask(ctxt_mask_temporal).to(device)
    seq_key_padding_mask = torch.cat((motion_key_padding_mask, ctxt_key_padding_mask), dim=1)
    if weights.mask_mode is None:
        seq_mask = None
    elif weights.mask_mode == "causal":
        motion_len = motion_feat.shape[1]
        seq_mask = torch.triu(torch.full((motion_len, motion_len), float("-inf"), device=device), diagonal=1)
    elif weights.mask_mode == "narrowband":
        window = round(weights.narrowband_length)
        motion_len = motion_feat.shape[1]
        idx = torch.arange(motion_len, device=device)
        dist = (idx[None, :] - idx[:, None]).abs()
        band = dist <= window
        seq_mask = torch.full((motion_len, motion_len), float("-inf"), device=device)
        seq_mask = seq_mask.masked_fill(band, 0.0)
    else:
        raise ValueError(f"Unsupported mask mode: {weights.mask_mode}")
    ctxt_feat = weights.ctxt_encoder(ctxt_input.to(motion_feat.dtype))
    if hasattr(weights, "text_refiner"):
        ctxt_feat = refine_text(weights.text_refiner, x=ctxt_feat, t=timesteps, mask=(ctxt_key_padding_mask == 0).to(device))
    bsz = x.shape[0]
    motion_len = motion_feat.shape[1]
    text_len = ctxt_feat.shape[1]
    total_len = motion_len + text_len
    mask_dtype = motion_feat.dtype
    attn_mask_double = build_double_stream_mask(bsz=bsz, motion_len=motion_len, text_len=text_len, dtype=mask_dtype, key_padding_mask=seq_key_padding_mask, attn_mask=seq_mask, device=device)
    for block in weights.double_blocks:
        motion_feat, ctxt_feat = infer_double_stream_block(block, motion_feat, ctxt_feat, adapter, attn_mask_double)
    split_len = motion_feat.shape[1]
    x = torch.cat((motion_feat, ctxt_feat), 1)
    attn_mask_single = build_single_stream_mask(bsz=bsz, split_len=split_len, total_len=total_len, dtype=mask_dtype, key_padding_mask=seq_key_padding_mask, attn_mask=seq_mask, device=device)
    for block in weights.single_blocks:
        x = infer_single_stream_block(block, x, split_len, adapter, attn_mask_single)
    x = x[:, :split_len, ...]
    if weights.insert_start_token:
        x = x[:, 1:, ...]
    if weights.with_long_skip_connection:
        x = final_layer(weights.long_skip_net, origin_feat, timestep_feat) + x
    predicted_res = final_layer(weights.final_layer, x, adapter)
    return predicted_res


def canonical_mask(input_mask: Tensor) -> Tensor:
    if input_mask.ndim == 1:
        input_mask = input_mask.unsqueeze(1)
    key_padding_mask = torch.where(input_mask, torch.zeros_like(input_mask, dtype=torch.float), torch.full_like(input_mask, float("-inf"), dtype=torch.float))
    return key_padding_mask


def build_double_stream_mask(bsz: int, motion_len: int, text_len: int, dtype: torch.dtype, key_padding_mask: Tensor | None, attn_mask: Tensor | None, device: torch.device) -> Tensor:
    """
    NOTE:
            motion_k  text_k
    motion_q [M→M]   [M→T]
    text_q   [T→M]   [T→T]
    only [M→M] contains given mask
    """
    total_len = motion_len + text_len
    base = torch.zeros((bsz, 1, total_len, total_len), dtype=dtype, device=device)
    if attn_mask is not None:
        if attn_mask.dim() != 2 or attn_mask.shape != (motion_len, motion_len):
            raise RuntimeError(f"attn_mask should be 2D with shape {(motion_len, motion_len)}, got {attn_mask.shape}")
        base[:, :, :motion_len, :motion_len] += attn_mask.view(1, 1, motion_len, motion_len)
    if key_padding_mask is not None:
        mask_total_len = key_padding_mask.shape[1]
        if mask_total_len == motion_len:
            pad = torch.zeros((bsz, text_len), dtype=key_padding_mask.dtype, device=device)
            key_padding_mask = torch.cat((key_padding_mask, pad), dim=-1)
        base = base + key_padding_mask.view(bsz, 1, 1, total_len)
    base[:, :, motion_len:, :motion_len] = float("-inf")
    return base


def build_single_stream_mask(bsz: int, split_len: int, total_len: int, dtype: torch.dtype, key_padding_mask: Tensor | None, attn_mask: Tensor | None, device: torch.device) -> Tensor:
    """
    NOTE:
            motion_k  text_k
    motion_q [M→M]   [M→T]
    text_q   [T→M]   [T→T]
    only [M→M] contains given mask
    """
    base = torch.zeros((bsz, 1, total_len, total_len), dtype=dtype, device=device)
    if attn_mask is not None:
        if attn_mask.dim() != 2 or attn_mask.shape != (split_len, split_len):
            raise RuntimeError(f"attn_mask should be 2D with shape {(split_len, split_len)}, got {attn_mask.shape}")
        base[:, :, :split_len, :split_len] += attn_mask.view(1, 1, split_len, split_len)
    if key_padding_mask is not None:
        mask_total_len = key_padding_mask.shape[1]
        if mask_total_len == split_len:
            pad = torch.zeros((bsz, total_len - split_len), dtype=key_padding_mask.dtype, device=device)
            key_padding_mask = torch.cat((key_padding_mask, pad), dim=-1)
        base = base + key_padding_mask.view(bsz, 1, 1, total_len)
    base[:, :, split_len:, :split_len] = float("-inf")
    return base


class HYMotionTransformerInfer:
    @staticmethod
    def infer(weights, inputs):
        # Matrix/attention work is BF16; integration and guidance stay FP32.
        with torch.autocast(inputs["x"].device.type, dtype=torch.bfloat16):
            prediction = infer_transformer(
                weights,
                x=inputs["x"].to(torch.bfloat16),
                ctxt_input=inputs["ctxt_input"],
                vtxt_input=inputs["vtxt_input"],
                timesteps=inputs["timesteps"],
                x_mask_temporal=inputs["x_mask_temporal"],
                ctxt_mask_temporal=inputs["ctxt_mask_temporal"],
            )
        return prediction.float()
