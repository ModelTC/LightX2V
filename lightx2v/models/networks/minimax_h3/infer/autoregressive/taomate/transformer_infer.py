"""Stage3 H3 transformer using LightX2V weight and clean-history attention."""

from dataclasses import replace
from functools import partial

import torch.distributed as dist

from lightx2v.common.ops.attn.utils.all2all import all2all_seq2head_qkv
from lightx2v.common.transformer_infer.transformer_infer import BaseTransformerInfer
from lightx2v.models.networks.minimax_h3.infer.autoregressive.transformer_infer import H3AutoregressiveTransformerInferMixin, shard_attention_output
from lightx2v.models.networks.minimax_h3.infer.offload.transformer_infer import MiniMaxH3OffloadTransformerInfer
from lightx2v.models.networks.minimax_h3.infer.transformer_infer import MiniMaxH3TransformerInfer


class TaoMateH3TransformerInfer(H3AutoregressiveTransformerInferMixin, MiniMaxH3TransformerInfer):
    """Reuse the H3 block math while replacing only self-attention."""

    def set_clean_kv_cache(self, clean_cache):
        from lightx2v.models.networks.minimax_h3.infer.autoregressive.taomate.attention import TaoMateH3Attention

        candidates = (self.config.get("ar_config") or {}).get("sage_segment_candidates")
        self.self_attn_backend = TaoMateH3Attention(clean_cache, sage=self.use_sage_attention, segment_candidates=candidates)

    def _run_prepared_block(
        self,
        hidden,
        adaln_indices,
        rope_cos,
        rope_sin,
        modulation,
        *,
        block_idx,
        block,
        pre,
        attention_state,
    ):
        prepared = replace(
            pre,
            hidden_states=hidden,
            adaln_indices=adaln_indices,
            rotary_emb=(rope_cos, rope_sin),
            attention_state=attention_state,
        )
        return BaseTransformerInfer.run_block(self, block_idx, block, hidden, prepared, modulation)

    def run_block(self, block_idx, block, hidden_states, pre):
        self.block_idx = block_idx
        cache = self.self_attn_backend.cache
        self._history_length = cache.history_tokens
        self._condition_count = int(self.scheduler.layout_cpu.text_indices.numel())
        seq_parallel_size = dist.get_world_size(self.seq_p_group) if self.seq_p_group is not None else 1
        attention_state = self.self_attn_backend.prepare_history(
            block_idx,
            token_count=pre.valid_sequence_length,
            heads=self.num_heads // seq_parallel_size,
            head_dim=self.head_dim,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
            condition_count=self._condition_count,
            history_length=self._history_length,
            media_end=int(self.scheduler.cu_seqlens_host[1]),
        )
        modulation = self._get_cached_adaln(block_idx) if self.use_adaln_cache else self._compute_adaln_table(block, pre)
        if self.scheduler.clean_commit:
            try:
                return self.infer_block(block, hidden_states, replace(pre, attention_state=attention_state), modulation)
            finally:
                cache.pool.end_layer(block_idx)
        runner = partial(self._run_prepared_block, block_idx=block_idx, block=block, pre=pre, attention_state=attention_state)
        inputs = (hidden_states, pre.adaln_indices, *pre.rotary_emb, modulation)
        if self.cuda_graph_stack is None or not hidden_states.is_cuda:
            try:
                return runner(*inputs)
            finally:
                cache.pool.end_layer(block_idx)

        variant = (
            block_idx,
            self._history_length,
            self._condition_count,
            self.scheduler.cu_seqlens_host[1],
            modulation.shape[0],
            pre.valid_sequence_length,
        )
        weights = self.get_graph_weight_bindings((block,))
        output = self.run_captured_block(
            (id(block), self.use_compile),
            runner,
            inputs,
            bindings=(*attention_state.bindings, *weights),
            variant=variant,
        )
        cache.pool.end_layer(block_idx)
        return output

    def _attention(self, weights, hidden_states, pre_infer_out):
        q, k, v = self._prepare_qkv(weights, hidden_states, pre_infer_out.rotary_emb)
        if self.seq_p_group is not None:
            q, k, v = all2all_seq2head_qkv(q, k, v, self.seq_p_group)
            length = pre_infer_out.valid_sequence_length
            q, k, v = q[:length], k[:length], v[:length]
        scheduler = self.scheduler
        output = self.self_attn_backend.apply(
            self.block_idx if scheduler.clean_commit else 0,
            weights.calculate,
            q,
            k,
            v,
            scheduler.token_tags,
            scheduler.commit_mask,
            scheduler.cu_seqlens_host,
            condition_count=self._condition_count,
            history_length=self._history_length,
            clean_commit=scheduler.clean_commit,
            softmax_scale=self.head_dim**-0.5,
            prepared=pre_infer_out.attention_state,
        )
        if self.seq_p_group is not None:
            output = shard_attention_output(output, self.seq_p_group)
        return weights.to_out.apply(output.flatten(1).to(self.infer_dtype))


class TaoMateH3OffloadTransformerInfer(TaoMateH3TransformerInfer, MiniMaxH3OffloadTransformerInfer):
    pass


__all__ = ["TaoMateH3TransformerInfer", "TaoMateH3OffloadTransformerInfer"]
