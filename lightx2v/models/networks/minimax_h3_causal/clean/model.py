"""Native DiT with selective clean-history KV and joint AV output."""

import torch
import torch.distributed as dist

from lightx2v.common.checkpoint.ggml_tensor import GGUF_BLOCK_TYPES, load_gguf_sd_ckpt, shard_gguf_columns
from lightx2v.common.ops.attn.utils.all2all import all2all_seq2head_qkv
from lightx2v.models.networks.minimax_h3.autoregressive_model import H3AutoregressiveModel
from lightx2v.models.networks.minimax_h3.infer.autoregressive.transformer_infer import shard_attention_output
from lightx2v.models.networks.minimax_h3.infer.module_io import MiniMaxH3VelocityOutput
from lightx2v.models.networks.minimax_h3.infer.offload.transformer_infer import MiniMaxH3OffloadTransformerInfer
from lightx2v.models.networks.minimax_h3.infer.post_infer import MiniMaxH3PostInfer
from lightx2v.models.networks.minimax_h3.infer.pre_infer import MiniMaxH3PreInfer
from lightx2v.models.networks.minimax_h3.infer.transformer_infer import MiniMaxH3TransformerInfer
from lightx2v.models.networks.minimax_h3.model import MiniMaxH3Model
from lightx2v.models.networks.minimax_h3_causal.clean.fp8_communication import FP8QKV, exchange_output_fp8, exchange_qkv_fp8
from lightx2v.models.networks.minimax_h3_causal.clean.module_io import MiniMaxH3CleanPreInferOutput


class MiniMaxH3CleanPreInfer(MiniMaxH3PreInfer):
    def project_audio(self, weights):
        if self.scheduler.generate_audio or self.scheduler.condition_phase:
            return super().project_audio(weights)
        # Driving audio stays fixed through denoising and clean commit.
        if self.scheduler.audio_embedding is None:
            self.scheduler.audio_embedding = super().project_audio(weights)
        return self.scheduler.audio_embedding

    def prepare_rope(self):
        if self.scheduler.prepared_rope is None:
            self.scheduler.prepared_rope = super().prepare_rope(), self._rotary_embedding(self.scheduler.key_position_ids)
        return self.scheduler.prepared_rope[0]

    def infer(self, weights, prompt_embeds):
        output = super().infer(weights, prompt_embeds)
        return MiniMaxH3CleanPreInferOutput(
            **vars(output),
            key_rotary_emb=self.scheduler.prepared_rope[1],
            valid_sequence_length=self.scheduler.layout.sequence_length,
        )


class MiniMaxH3CleanTransformerInfer(MiniMaxH3TransformerInfer):
    def __init__(self, config):
        super().__init__(config)
        parallel = self.ulysses_kwargs if self.seq_p_group is not None else {}
        self.fp8_communication = parallel.get("quant_scheme") is not None
        if self.fp8_communication and (parallel["quant_scheme"] != "fp8" or parallel["prepost_backend"] != "triton" or not parallel["tensor_fusion"]):
            raise ValueError("CleanAR quantized communication requires FP8, Triton pre/post and seq_p_tensor_fusion=true")
        if self.fp8_communication and config.get("rms_type", "torch_native") != "torch_native":
            raise ValueError("CleanAR fused FP8 exchange requires torch_native Q/K RMSNorm")
        self._cache_block = self._infer_cache_block
        if self.use_compile:
            if self.compile_backend == "default":
                self._cache_block = torch.compile(self._cache_block, dynamic=None, options=self.compile_options)
            else:
                self._cache_block = torch.compile(self._cache_block, dynamic=None, backend=self._compile_backend_obj)

    def run_block(self, block_idx, block, hidden_states, pre_infer_out):
        # Only KV is consumed from the final clean block. Compile its shortened
        # forward separately to preserve the ordinary block graphs.
        if block_idx == self.config["num_layers"] - 1 and self.scheduler.clean_phase:
            modulation = self._get_cached_adaln(block_idx)
            return self._cache_block(block, hidden_states, pre_infer_out, modulation)
        return super().run_block(block_idx, block, hidden_states, pre_infer_out)

    def _infer_cache_block(self, weights, hidden_states, pre, modulation):
        shift, scale, *_ = modulation.chunk(6, dim=-1)
        normed = self._modulated_norm(weights.norm1, hidden_states, shift, scale, pre.adaln_indices)
        self._prepare_attention_qkv(weights.attn, normed, pre)

    def _prepare_attention_qkv(self, weights, hidden_states, pre):
        length = pre.valid_sequence_length
        if self.fp8_communication:
            q, k, v = (value.unflatten(-1, (self.num_heads, self.head_dim)) for value in self.project_qkv(weights, hidden_states))
            group = self.seq_p_group
            size = dist.get_world_size(group)
            shape = (length, q.shape[1] // size, q.shape[2])
            packed = exchange_qkv_fp8(
                q,
                k,
                v,
                q_weight=weights.norm_q._get_actual_weight(),
                k_weight=weights.norm_k._get_actual_weight(),
                eps=weights.norm_q.eps,
                group_name=group.group_name,
                size=size,
            )
            qkv = FP8QKV(packed, shape, q.dtype)
        else:
            q, k, v = self._prepare_qkv(weights, hidden_states, None)
            if self.seq_p_group is not None:
                q, k, v = all2all_seq2head_qkv(q, k, v, self.seq_p_group)
            qkv = (q[:length], k[:length], v[:length])
        # Commit normalized, unrotated K before applying the current history RoPE.
        state = pre.sequence_parallel_state
        query_freqs = state.rotary_emb if state is not None else pre.rotary_emb
        return self.scheduler.cache.get_attention_qkv(qkv, self.block_idx, attention=weights.calculate, rope=weights.rope, query_freqs=query_freqs, key_freqs=pre.key_rotary_emb)

    def _attention(self, weights, hidden_states, pre):
        q, k, v = self._prepare_attention_qkv(weights, hidden_states, pre)
        length = pre.valid_sequence_length
        output = weights.calculate.apply(q=q, k=k, v=v, causal=False).reshape(length, q.shape[1], q.shape[2])
        if self.seq_p_group is not None:
            if self.fp8_communication:
                group = self.seq_p_group
                output = exchange_output_fp8(output.contiguous(), group.group_name, dist.get_world_size(group))
            else:
                output = shard_attention_output(output, self.seq_p_group)
        return weights.to_out.apply(output.flatten(1).to(self.infer_dtype))


class MiniMaxH3CleanBlockOffloadInfer(MiniMaxH3CleanTransformerInfer, MiniMaxH3OffloadTransformerInfer):
    """Run clean attention with H3's double-buffered block dispatcher."""


class MiniMaxH3CleanPostInfer(MiniMaxH3PostInfer):
    def __init__(self, config):
        super().__init__(config)
        self.seq_p_group = config["device_mesh"].get_group(mesh_dim="seq_p") if config.get("seq_parallel", False) else None

    def infer(self, weights, hidden_states, pre):
        if self.scheduler.clean_phase:
            return MiniMaxH3VelocityOutput(video=None, audio=None)
        hidden_states = self.norm_out(weights, hidden_states, pre)
        outputs = []
        # Project the sequence shards before gather, matching Zoe's GEMM shapes.
        heads = [(weights.proj_out, pre.video_indices)]
        if self.scheduler.generate_audio:
            heads.append((weights.audio_proj_out, pre.audio_indices))
        for head, indices in heads:
            output = head.apply(hidden_states)
            if self.seq_p_group is not None:
                gathered = output.new_empty((output.shape[0] * dist.get_world_size(self.seq_p_group), output.shape[1]))
                dist.all_gather_into_tensor(gathered, output.contiguous(), group=self.seq_p_group)
                output = gathered[: pre.valid_sequence_length]
            outputs.append(output.index_select(0, indices))
        return MiniMaxH3VelocityOutput(video=outputs[0], audio=outputs[1] if self.scheduler.generate_audio else None)


class MiniMaxH3CleanModel(H3AutoregressiveModel, MiniMaxH3Model):
    quant_schemes = MiniMaxH3Model.quant_schemes | GGUF_BLOCK_TYPES.keys()

    def _select_tensor_parallel_shard(self, key, tensor):
        scheme = self.config.get("dit_quant_scheme")
        if self.tp_size > 1 and scheme in GGUF_BLOCK_TYPES and tensor.dtype == torch.uint8 and self._tp_split_type(key) == "row":
            return shard_gguf_columns(tensor, scheme, self.tp_rank, self.tp_size)
        return super()._select_tensor_parallel_shard(key, tensor)

    def _load_quant_ckpt(self, unified_dtype, sensitive_layer):
        scheme = self.config.get("dit_quant_scheme")
        if scheme not in GGUF_BLOCK_TYPES:
            return super()._load_quant_ckpt(unified_dtype, sensitive_layer)
        tensors = load_gguf_sd_ckpt(self.config["dit_quantized_ckpt"], packed_type=GGUF_BLOCK_TYPES[scheme], remove_keys=self.remove_keys)
        self._record_checkpoint_metadata(tensors)
        # The SP broadcaster allocates the device copy on every rank, including rank 0.
        broadcast = not self.use_tp and self.config.get("device_mesh") is not None and self.config.get("load_from_rank0", False)
        device = "cpu" if broadcast else self.device
        return {key: self._select_tensor_parallel_shard(key, tensor).to(device) for key, tensor in tensors.items()}

    def _init_infer_class(self):
        self.pre_infer_class = MiniMaxH3CleanPreInfer
        self.transformer_infer_class = MiniMaxH3CleanBlockOffloadInfer if self.block_offload else MiniMaxH3CleanTransformerInfer
        self.post_infer_class = MiniMaxH3CleanPostInfer

    @torch.no_grad()
    def _infer_cond_uncond(self, inputs, infer_condition=True):
        pre = self.pre_infer.infer(self.pre_weight, inputs["text_encoder_output"]["prompt_embeds"])
        if self.seq_p_group is not None:
            pre = self._seq_parallel_pre_process(pre)
        hidden = self.transformer_infer.infer(self.transformer_weights, pre)
        return self.post_infer.infer(self.post_weight, hidden, pre)

    def reset_autoregressive_state(self):
        if self.scheduler.cache is not None:
            self.scheduler.cache.clear()
            self.scheduler.cache = None

    def reset_cuda_graph(self):
        # The clean-cache path does not capture CUDA Graphs.
        pass
