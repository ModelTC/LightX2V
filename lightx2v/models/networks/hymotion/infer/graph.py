"""Capture a fixed-shape classifier-free guidance step on supported accelerators."""

import torch

from lightx2v.utils.registry_factory import ROPE_REGISTER
from lightx2v_platform.ops.hymotion import GraphReplay, graph_blocks

from .encoders import apply_mlp, final_layer
from .hymotion_mmdit import joint_qk


def fused_blocks(ops, weights, motion, text, adapter, mask):
    for block in weights.double_blocks:
        m_shift, m_scale, m_gate, m_ff_shift, m_ff_scale, m_ff_gate = block.motion_mod.linear(block.motion_mod.act(adapter)).chunk(6, dim=-1)
        t_shift, t_scale, t_gate, t_ff_shift, t_ff_scale, t_ff_gate = block.text_mod.linear(block.text_mod.act(adapter)).chunk(6, dim=-1)
        motion_qkv = block.motion_qkv(ops.adaptive(motion, m_shift, m_scale))
        text_qkv = block.text_qkv(ops.adaptive(text, t_shift, t_scale))
        attention = ops.attention(mask, (motion_qkv, block.motion_q_norm, block.motion_k_norm), (text_qkv, block.text_q_norm, block.text_k_norm))
        motion_out, text_out = attention.split((motion.size(1), text.size(1)), dim=1)
        motion = ops.residual(motion, block.motion_out_proj(motion_out), m_gate)
        motion = ops.residual(motion, apply_mlp(block.motion_mlp, ops.adaptive(motion, m_ff_shift, m_ff_scale)), m_ff_gate)
        text = ops.residual(text, block.text_out_proj(text_out), t_gate)
        text = ops.residual(text, apply_mlp(block.text_mlp, ops.adaptive(text, t_ff_shift, t_ff_scale)), t_ff_gate)

    x = torch.cat((motion, text), dim=1)
    for block in weights.single_blocks:
        shift, scale, gate = block.modulation.linear(block.modulation.act(adapter)).chunk(3, dim=-1)
        projected = block.linear1(ops.adaptive(x, shift, scale))
        attention = ops.attention(mask, (projected, block.q_norm, block.k_norm))
        hidden = block.mlp_act(projected[:, :, 3 * block.feat_dim :])
        x = ops.residual(x, block.linear2(torch.cat((attention, hidden), dim=2)), gate)
    return x


class HYMotionGraph:
    def __init__(self, transformer, weights, text_length):
        self.transformer = transformer
        self.weights = weights.motion_transformer
        if self.weights.apply_rope_to_single_branch:
            raise ValueError("HY-Motion graph replay requires joint motion and text RoPE")
        rotary = self.weights.double_blocks[0].rotary_emb
        self.replay = GraphReplay(rotary.cos.device)
        self.backend = self.replay.backend
        self.rope = ROPE_REGISTER[self.backend.rope]()
        length = weights.train_frames + text_length
        self.freqs = self.rope.prepare_freqs((rotary.cos[:length], rotary.sin[:length]))
        self.fused = graph_blocks(self.weights, self.freqs, weights.train_frames, text_length)
        # A single CFG sample pairs unconditional and conditional inputs.
        self.shapes = (
            (2, weights.train_frames, self.weights.motion_input_dim),
            (2, text_length, weights.null_ctxt_input.size(-1)),
            (2, 1, weights.null_vtxt_feat.size(-1)),
            (2,),
            (2, 1, length, length),
            (2, text_length),
        )

    def _rotate(self, _rotary, motion_q, motion_k, text_q, text_k):
        q, k = joint_qk(motion_q, motion_k, text_q, text_k)
        return self.rope.apply(q, k, self.freqs)

    def _blocks(self, motion, text, adapter, mask):
        if self.fused is not None:
            features = fused_blocks(self.fused, self.weights, motion, text, adapter, mask)
        else:
            features = self.transformer.run_blocks(self.weights, motion, text, adapter, mask, self._rotate)
        if self.backend.capture_projection:
            return final_layer(self.weights.final_layer, features[:, : motion.shape[1]], adapter)
        return features

    def _step(self, x, ctxt, vtxt, timesteps, mask, text_mask):
        prepared = self.transformer.prepare(self.weights, x, ctxt, vtxt, timesteps, text_mask)
        return self._blocks(*prepared, mask)

    def infer(self, weights, x, ctxt_input, vtxt_input, timesteps, attn_mask, ctxt_mask_temporal):
        args = (x, ctxt_input, vtxt_input, timesteps, attn_mask, ctxt_mask_temporal)
        if weights is not self.weights or x.dtype != torch.bfloat16 or not self.replay.accepts(args, self.shapes):
            return self.transformer.infer(weights, *args)

        # Copy graph-owned outputs before the next replay overwrites them.
        if self.backend.capture_conditioning:
            return self.replay.run(self._step, args).clone()

        motion, text, adapter = self.transformer.prepare(weights, x, ctxt_input, vtxt_input, timesteps, ctxt_mask_temporal)
        if self.fused is not None:
            attn_mask = self.fused.blocked_positions(attn_mask)
        output = self.replay.run(self._blocks, (motion, text, adapter, attn_mask))
        if self.backend.capture_projection:
            return output.clone()
        return final_layer(weights.final_layer, output[:, : x.shape[1]], adapter)
