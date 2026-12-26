"""Capture a fixed-shape classifier-free guidance step on supported accelerators."""

import torch

from lightx2v.utils.registry_factory import ROPE_REGISTER
from lightx2v_platform.ops.hymotion import GraphReplay

from .encoders import final_layer
from .hymotion_mmdit import joint_qk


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
        output = self.replay.run(self._blocks, (motion, text, adapter, attn_mask))
        if self.backend.capture_projection:
            return output.clone()
        return final_layer(weights.final_layer, output[:, : x.shape[1]], adapter)
