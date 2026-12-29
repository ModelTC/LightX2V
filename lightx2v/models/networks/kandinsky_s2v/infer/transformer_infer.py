import torch

from lightx2v.common.ops.indexed_modulation import indexed_affine
from lightx2v.common.transformer_infer.transformer_infer import BaseTransformerInfer
from lightx2v.models.networks.kandinsky_s2v.infer.blocks import attention, feed_forward, project_qkv, sdpa
from lightx2v.models.networks.kandinsky_s2v.infer.utils import layer_norm, silu


class KandinskyS2VTransformerInfer(BaseTransformerInfer):
    def __init__(self, config, seq_p_group=None):
        self.config = config
        self.num_heads = config["num_heads"]
        self.audio_layers = frozenset(config["audio_inject_layers"])
        self.seq_p_group = seq_p_group
        self.init_compile(config)

    def infer(self, weights, pre_infer_out):
        x = pre_infer_out.visual
        for block_idx, block in enumerate(weights.blocks):
            x = self.run_block(block_idx, block, x, pre_infer_out, block_idx in self.audio_layers)
        return x

    def infer_block(self, weights, x, pre_infer_out, enable_audio):
        index = pre_infer_out.time_index
        attn_params, cross_params, ff_params = weights.modulation.apply(silu(pre_infer_out.time_embed_full)).chunk(3, dim=-1)

        shift, scale, gate = attn_params.chunk(3, dim=-1)
        out = indexed_affine(layer_norm(x), scale, shift, index, modulate=True).type_as(x)
        out = self.self_attention(weights.self_attention, out, pre_infer_out)
        x = indexed_affine(out.float(), gate, x.float(), index, modulate=False).type_as(x)

        shift, scale, gate = cross_params.chunk(3, dim=-1)
        out = indexed_affine(layer_norm(x), scale, shift, index, modulate=True).type_as(x)
        out = attention(weights.cross_attention, out, self.num_heads, cond=pre_infer_out.text)
        x = indexed_affine(out.float(), gate, x.float(), index, modulate=False).type_as(x)

        plan = pre_infer_out.audio_plan
        if enable_audio and not plan.empty:
            # Speech conditions only the noisy tokens, frame by frame, through an ungated residual.
            noisy = x[plan.row_start : plan.row_end]
            out = layer_norm(noisy, weights.audio_norm_weight.tensor, weights.audio_norm_bias.tensor).type_as(noisy)
            query, key, value = project_qkv(weights.audio_attention, out, self.num_heads, cond=pre_infer_out.audio)
            out = sdpa(weights.audio_attention.calculate, plan.to_grid(query), key[plan.kv_index], value[plan.kv_index], plan.kv_mask)
            out = weights.audio_attention.out_layer.apply(plan.from_grid(out))
            x = torch.cat([x[: plan.row_start], noisy + out, x[plan.row_end :]])

        shift, scale, gate = ff_params.chunk(3, dim=-1)
        out = indexed_affine(layer_norm(x), scale, shift, index, modulate=True).type_as(x)
        out = feed_forward(weights.feed_forward, out)
        return indexed_affine(out.float(), gate, x.float(), index, modulate=False).type_as(x)

    def self_attention(self, weights, x, pre_infer_out):
        query, key, value = project_qkv(weights, x, self.num_heads, rope=pre_infer_out.rope)
        if self.seq_p_group is None:
            out = sdpa(weights.calculate, query, key, value)
        else:
            out, _ = weights.calculate_parallel.apply(
                q=query,
                k=key,
                v=value,
                attention_module=weights.calculate,
                seq_p_group=self.seq_p_group,
                valid_seq_len=pre_infer_out.seq_len,
            )
        return weights.out_layer.apply(out)
