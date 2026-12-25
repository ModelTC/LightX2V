"""Batch-one SDPA flow with a separate condition cache per sampler invocation."""

import torch

from lightx2v.common.ops.sparse import SparseTensor
from lightx2v.common.ops.sparse.attention.rope import RotaryPositionEmbedder

from .transformer_infer import Trellis2TransformerInfer


def supports_shared_flow(model, noise, cond, neg_cond):
    w = model.weights
    if model.resolution not in (16, 32) or not w.share_mod or w.pe_mode != "rope":
        return False
    if noise.shape[0] != 1 or w.dtype != torch.bfloat16:
        return False
    if not all(isinstance(c, torch.Tensor) and c.ndim == 3 and c.shape[0] == 1 for c in (cond, neg_cond)):
        return False
    return all(
        a.attention.backend == "torch_sdpa" and a.num_heads == 12 and a.qk_rms_norm and a.use_rope == (a._type == "self") and a.q_rms_norm.gamma.tensor.shape == (12, 128)
        for b in w.blocks
        for a in (b.self_attn, b.cross_attn)
    )


class SharedFlow(Trellis2TransformerInfer):
    def __init__(self, model, noise, plan):
        self.cache = {}
        self.flat = plan.flat_attention
        self.heads = plan.heads
        self.weights = model.weights
        self.coords = noise.coords if self.weights.sparse else None
        self.phase = self.weights.rope_phases
        if self.weights.sparse and self.flat:
            # One immutable sequence of coordinates for all steps of this sampler.
            self.phase = RotaryPositionEmbedder.forward(self.weights.blocks[0].self_attn.rope, self.coords[:, 1:])

    def __call__(self, x, t, cond, **kwargs):
        if self.weights.sparse:
            if self.flat and x.coords is not self.coords:
                self.coords = x.coords
                self.phase = RotaryPositionEmbedder.forward(self.weights.blocks[0].self_attn.rope, self.coords[:, 1:])
            return self.infer_sparse_flow(self.weights, x, t, cond, **kwargs)
        return self.infer_dense_flow(self.weights, x, t, cond)

    def cross(self, w, x, ctx):
        sparse = isinstance(x, SparseTensor)
        query = x.feats if sparse else x
        q = w.to_q.apply(query).reshape(*query.shape[:-1], w.num_heads, -1)
        prepared = self.heads(q.view(-1, 12, 128), w.q_rms_norm.gamma.tensor) if self.heads is not None else None
        q = self.infer_qk_norm(w.q_rms_norm, q) if prepared is None else prepared.view_as(q)
        key = (id(w), id(ctx))
        if key not in self.cache:
            k, v = w.to_kv.apply(ctx).reshape(*ctx.shape[:2], 2, w.num_heads, -1).unbind(-3)
            self.cache[key] = (ctx, self.infer_qk_norm(w.k_rms_norm, k).contiguous(), v.contiguous())
        _, k, v = self.cache[key]
        if sparse and not self.flat:
            y = w.attention(x.replace(q), k, v)
            return y.replace(w.to_out.apply(y.feats.flatten(-2)))
        y = w.attention(q.unsqueeze(0) if sparse else q, k, v)
        y = w.to_out.apply(y.reshape(query.shape))
        return x.replace(y) if sparse else y

    def flat_self(self, w, h):
        z = w.to_qkv.apply(h).view(-1, 3, w.num_heads, 128)
        prepared = self.heads(z, w.q_rms_norm.gamma.tensor, w.k_rms_norm.gamma.tensor, self.phase) if self.heads is not None else None
        if prepared is None:
            q, k, v = z.unbind(1)
            q = RotaryPositionEmbedder.apply_rotary_embedding(self.infer_qk_norm(w.q_rms_norm, q), self.phase)
            k = RotaryPositionEmbedder.apply_rotary_embedding(self.infer_qk_norm(w.k_rms_norm, k), self.phase)
        else:
            q, k, v = prepared
        y = w.attention(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0))
        return w.to_out.apply(y.reshape(h.shape))

    def infer_attention(self, w, x, context=None, phases=None):
        if w._type == "cross":
            return self.cross(w, x, context)
        if self.flat:
            return self.flat_self(w, x)
        return super().infer_attention(w, x, context, phases)

    def infer_sparse_attention(self, w, x, context=None):
        if w._type == "cross":
            return self.cross(w, x, context)
        if self.flat:
            return x.replace(self.flat_self(w, x.feats))
        q, k, v = w.to_qkv.apply(x.feats).reshape(-1, 3, w.num_heads, 128).unbind(1)
        q, k = w.rope(x.replace(self.infer_qk_norm(w.q_rms_norm, q)), x.replace(self.infer_qk_norm(w.k_rms_norm, k)))
        h = w.attention(q, k, x.replace(v))
        return h.replace(w.to_out.apply(h.feats.flatten(-2)))

    def infer_sparse_block(self, w, x, mod, context):
        shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp = (w.modulation.tensor + mod).to(mod.dtype).chunk(6, dim=1)
        h = w.norm1.apply(x.feats.float()).to(x.dtype) * (1 + scale_attn) + shift_attn
        val = self.infer_sparse_attention(w.self_attn, x.replace(h)).feats
        y = x.feats + val * gate_attn
        h = w.norm2.apply(y.float()).to(x.dtype)
        y = y + self.infer_sparse_attention(w.cross_attn, x.replace(h), context).feats
        h = w.norm3.apply(y.float()).to(x.dtype) * (1 + scale_mlp) + shift_mlp
        return x.replace(y + self.infer_feed_forward(w.mlp, h) * gate_mlp)
