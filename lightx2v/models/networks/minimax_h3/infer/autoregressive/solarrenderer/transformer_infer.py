"""Solar block-causal attention with H3 block execution and offload."""

from dataclasses import replace

import torch
import torch.distributed as dist
import torch.nn.functional as F

from lightx2v.common.ops.attn.utils.all2all import all2all_head2seq, all2all_seq2head_qkv

from ...offload.transformer_infer import MiniMaxH3OffloadTransformerInfer
from ...transformer_infer import MiniMaxH3TransformerInfer
from .kv_cache import SolarKVBuffer, segment_attention


class SolarCausalTransformerInfer(MiniMaxH3TransformerInfer):
    def init_compile(self, config):
        if config.get("use_compile", False):
            # History, clean commits, structure windows and partial tails need
            # more than Dynamo's default eight guarded graph signatures.
            torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 32)
        super().init_compile(config)

    def run_block(self, block_idx, block, hidden_states, pre):
        # Cache lookup and allocation stay outside the compiled block. Each
        # graph takes the current layer's buffers explicitly, including offload.
        heads = self.num_heads // (dist.get_world_size(self.seq_p_group) if self.seq_p_group is not None else 1)
        pool = None
        if self.config.get("use_kv_buffer", False):
            pool = self.scheduler.kv_buffers.get(block_idx)
            if pool is None:
                capacity = min(self.scheduler.frames, 30) * (self.scheduler.height // 2) * (self.scheduler.width // 2)
                pool = SolarKVBuffer(hidden_states, capacity, heads, self.head_dim)
                self.scheduler.kv_buffers[block_idx] = pool
            start, stop = self.scheduler.target_span
            pool.prepare(self.scheduler.chunk_index, stop - start)
            key, value, write_key, write_value = pool.views(self.scheduler.clean_phase)
        else:
            layers = self.scheduler.cache.setdefault(block_idx, {})
            empty = hidden_states.new_empty((0, heads, self.head_dim))
            history = [layers[c] for c in self.scheduler.history_chunks]
            key = torch.cat([item[0] for item in history]) if history else empty
            value = torch.cat([item[1] for item in history]) if history else empty
            if self.scheduler.clean_phase:
                start, stop = self.scheduler.target_span
                write_key = hidden_states.new_empty((stop - start, heads, self.head_dim))
                write_value = torch.empty_like(write_key)
            else:
                write_key, write_value = empty, empty
        prepared = replace(pre, history_key=key, history_value=value, write_key=write_key, write_value=write_value)
        output = super().run_block(block_idx, block, hidden_states, prepared)
        if self.scheduler.clean_phase:
            if pool is not None:
                self.scheduler.cache[block_idx] = pool.commit()
            else:
                layers[self.scheduler.chunk_index] = (write_key, write_value)
        return output

    def _attention(self, weights, hidden_states, pre, base_out=None):
        q, k, v = self._prepare_qkv(weights, hidden_states, pre.rotary_emb)
        if self.seq_p_group is not None:
            q, k, v = all2all_seq2head_qkv(q, k, v, self.seq_p_group)
        padded_length = q.shape[0]
        length = pre.valid_length
        if self.scheduler.condition_cache is not None:
            output = self.scheduler.condition_cache.attend(self.block_idx, q[:length], k[:length], v[:length], pre, self.scheduler, self.config["attn_type"])
        else:
            output = segment_attention(q[:length], k[:length], v[:length], pre.history_key, pre.history_value, pre.segment_plan, pre.write_key, pre.write_value, self.config["attn_type"])
        if self.seq_p_group is not None:
            output = F.pad(output, (0, 0, 0, 0, 0, padded_length - length))
            output = all2all_head2seq(output, self.seq_p_group)
        return weights.to_out.apply(output.flatten(1).to(self.infer_dtype))


class SolarCausalOffloadTransformerInfer(SolarCausalTransformerInfer, MiniMaxH3OffloadTransformerInfer):
    pass
