import torch
import torch.distributed as dist
import torch.nn.functional as F

from lightx2v.common.ops.norm.rms_norm_weight import apply_qk_rms_norm
from lightx2v.common.ops.silu_mul import fused_silu_mul
from lightx2v.common.transformer_infer.transformer_infer import BaseTransformerInfer
from lightx2v.utils.registry_factory import ROPE_REGISTER
from lightx2v_platform.ops.utils import amd_rocm


def _concat_kv(prefix, current, head_major):
    if head_major:
        # Keep the [tokens, heads, dim] interface, but give SDPA contiguous tokens per head.
        return torch.cat((prefix.transpose(0, 1), current.transpose(0, 1)), dim=1).transpose(0, 1)
    return torch.cat((prefix, current))


class QwenImage21TransformerInfer(BaseTransformerInfer):
    def __init__(self, config):
        self.config = config
        if config.get("tensor_parallel", False):
            tp_group = config["device_mesh"].get_group(mesh_dim="tensor_p")
            tp_size = dist.get_world_size(tp_group)
        else:
            tp_size = 1
        self.heads = config["num_attention_heads"] // tp_size
        self.head_dim = config["attention_head_dim"]
        self.use_fused_qk_rms_norm = config.get("fused_qk_rms_norm", True)
        self.use_fused_block_ops = config.get("fused_block_ops", True) and config.get("modulate_type", "triton") == "triton"
        self.fused_block_min_tokens = config.get("fused_block_min_tokens", 1024)
        if self.use_fused_block_ops:
            from . import triton_ops

            self.block_ops = triton_ops
        self.rope = ROPE_REGISTER[config.get("rope_type", "torch_complex_rope")](layout="interleaved", compute_dtype=torch.float32)
        self.rope.set_config(config)
        self.seq_parallel = config.get("seq_parallel", False)
        if self.seq_parallel:
            self.seq_p_group = config["device_mesh"].get_group(mesh_dim="seq_p")
            parallel = config["parallel"]
            self.seq_p_prepost_backend = parallel.get("seq_p_prepost_backend", "torch")
            self.seq_p_a2a_backend = parallel.get("seq_p_a2a_backend", "torch")
            self.seq_p_quant_scheme = parallel.get("seq_p_quant_scheme")
            self.seq_p_tensor_fusion = parallel.get("seq_p_tensor_fusion", False)
            self.seq_p_head_parallel = parallel.get("seq_p_head_parallel", False)
            self.seq_p_head_parallel_group_size = int(parallel.get("seq_p_head_parallel_group_size", 1))
        else:
            self.seq_p_group = None
        self.init_compile(config)

    def _modulation(self, state):
        # One timestep per stream; the same modulation is shared by all blocks.
        scale1, gate1, scale2, gate2 = state.modulation.chunk(4, -1)
        return 1 + scale1, gate1.tanh(), 1 + scale2, gate2.tanh()

    def _use_head_major_kv(self, hidden_states):
        return not self.seq_parallel and self.config.get("attn_type", "torch_sdpa") == "torch_sdpa" and amd_rocm.prefer_head_major_sdpa(hidden_states)

    def _qkv(self, block, x, scale, rotary, rotary_positions):
        h = block.norm1.apply(x) * scale
        q = block.q.apply(h).reshape(-1, self.heads, self.head_dim)
        k = block.k.apply(h).reshape_as(q)
        v = block.v.apply(h).reshape_as(q)
        q, k = apply_qk_rms_norm(q, k, block.norm_q, block.norm_k, use_triton=self.use_fused_qk_rms_norm)
        q, k = self.rope.apply(q, k, rotary, positions=rotary_positions)
        return q, k, v

    def _finish_block(self, block, x, attention, modulation):
        _, gate1, scale2, gate2 = modulation
        # Short sequences are launch-bound; eager Torch is faster there.
        if self.use_fused_block_ops and x.shape[0] >= self.fused_block_min_tokens:
            x, h = self.block_ops.fused_residual_norm_scale(x, block.out.apply(attention), gate1, scale2, block.norm2.eps)
            hidden = fused_silu_mul(block.gate.apply(h), block.up.apply(h))
            return self.block_ops.fused_residual_add(x, block.down.apply(hidden), gate2)

        x = x + gate1 * block.out.apply(attention)
        h = block.norm2.apply(x) * scale2
        x = x + gate2 * block.down.apply(F.silu(block.gate.apply(h)) * block.up.apply(h))
        return x.clamp(-65504, 65504) if x.dtype == torch.float16 else x

    def prefill_block(self, index, block, x, modulation, state, cache):
        """Run one condition-prefix block and store its K/V."""
        q, k, v = self._qkv(block, x, modulation[0], state.rotary, state.rotary_positions)
        cache.store_kv(k, v, index)
        attention = x.new_empty((x.shape[0], self.heads * self.head_dim))
        for begin, end, is_text in state.layout.segments:
            mask = None
            if is_text:
                mask = torch.arange(end, device=x.device)[None] <= torch.arange(begin, end, device=x.device)[:, None]
            op = block.prefix_attention if is_text else block.attention
            attention[begin:end] = op.apply(q[begin:end], k[:end], v[:end], attn_mask=mask)
        return self._finish_block(block, x, attention, modulation)

    def _prefill_blocks(self, blocks, x, modulation, state, cache):
        for index, block in enumerate(blocks):
            x = self.prefill_block(index, block, x, modulation, state, cache)
        return x

    def prefill(self, weights, state, cache):
        """Run the condition prefix once and store every layer's K/V."""
        modulation = self._modulation(state)
        self._prefill_blocks(weights.blocks, state.hidden_states, modulation, state, cache)

    def infer_block(self, block, x, modulation, rotary, rotary_positions, cached_k, cached_v, head_major_kv):
        q, k, v = self._qkv(block, x, modulation[0], rotary, rotary_positions)
        if self.seq_parallel:
            attention, _ = block.calculate_parallel.apply(
                q=q,
                k=k,
                v=v,
                aux_q=None,
                aux_k=cached_k,
                aux_v=cached_v,
                attention_module=block.attention,
                seq_p_group=self.seq_p_group,
                prepost_backend=self.seq_p_prepost_backend,
                a2a_backend=self.seq_p_a2a_backend,
                quant_scheme=self.seq_p_quant_scheme,
                tensor_fusion=self.seq_p_tensor_fusion,
                head_parallel=self.seq_p_head_parallel,
                head_parallel_group_size=self.seq_p_head_parallel_group_size,
                aux_first=True,
                attention_kwargs={},
            )
        else:
            k = _concat_kv(cached_k, k, head_major_kv)
            v = _concat_kv(cached_v, v, head_major_kv)
            attention = block.attention.apply(q, k, v)
        return self._finish_block(block, x, attention, modulation)

    def _infer_blocks(self, blocks, x, modulation, state, cache, head_major_kv):
        for index, block in enumerate(blocks):
            x = self.run_block(
                index,
                block,
                x,
                modulation,
                state.rotary,
                state.rotary_positions,
                cache.k_cache(index),
                cache.v_cache(index),
                head_major_kv,
            )
        return x

    def infer(self, weights, state, cache):
        """Denoise only target tokens, attending to the prefilled condition K/V."""
        if not cache.is_ready():
            raise RuntimeError("Condition KV must be prefilled before denoising")
        # Keep the SDPA backend query outside the compiled block graph.
        head_major_kv = self._use_head_major_kv(state.hidden_states)
        modulation = self._modulation(state)
        return self._infer_blocks(weights.blocks, state.hidden_states, modulation, state, cache, head_major_kv)
