from functools import cache, partial

import torch
import torch.distributed as dist
import torch.nn.functional as F
from loguru import logger

from lightx2v.common.ops.indexed_modulation import indexed_affine
from lightx2v.common.ops.mm.lora_consumer import ProjectionParts, base_projection, gated_residual_consumer, project_parts, swiglu_consumer
from lightx2v.common.transformer_infer.transformer_infer import BaseTransformerInfer
from lightx2v.models.networks.minimax_h3.adaln_cache import load_persistent_adaln_cache
from lightx2v.models.networks.minimax_h3.infer import fused_qkv
from lightx2v.utils.envs import GET_DTYPE, GET_SENSITIVE_DTYPE
from lightx2v.utils.registry_factory import QKV_NORM_ROPE_REGISTER
from lightx2v_platform.base.global_var import AI_DEVICE


@cache
def _warn_fused_qkv_fallback_once():
    logger.warning("Fused QKV projection is unavailable (for example, because LoRA/diff weights are active); falling back to separate Q/K/V projections")


@cache
def _warn_qkv_norm_rope_fallback_once(backend):
    logger.warning(
        "Fused QKV Norm/RoPE backend '{}' is unavailable or incompatible with the current inputs; falling back to separate Norm and RoPE operations",
        backend,
    )


class MiniMaxH3TransformerInfer(BaseTransformerInfer):
    def __init__(self, config):
        self.config = config
        self.hidden_size = int(config.get("hidden_size", 5376))
        global_num_heads = int(config.get("num_attention_heads", 56))
        if config.get("tensor_parallel", False):
            self.tp_group = config["device_mesh"].get_group(mesh_dim="tensor_p")
            self.tp_size = dist.get_world_size(self.tp_group)
        else:
            self.tp_group = None
            self.tp_size = 1
        self.num_heads = global_num_heads // self.tp_size
        self.head_dim = int(config.get("attention_head_dim", 128))
        self.infer_dtype = GET_DTYPE()
        self.use_lora_consumer = config.get("lora_mode", "merge") == "consumer"
        self.use_fused_qkv = bool(config.get("use_fused_qkv", False))
        self.use_fused_qkv_norm_rope = bool(config.get("use_fused_qkv_norm_rope", False))
        self.qkv_norm_rope_type = config.get("qkv_norm_rope_type", "triton")
        if self.qkv_norm_rope_type not in QKV_NORM_ROPE_REGISTER:
            raise ValueError(f"Unsupported qkv_norm_rope_type: {self.qkv_norm_rope_type}")
        self.qkv_norm_rope = QKV_NORM_ROPE_REGISTER[self.qkv_norm_rope_type]()
        cuda_triton = AI_DEVICE == "cuda" and torch.version.cuda is not None and fused_qkv.triton is not None
        cuda_bf16 = cuda_triton and self.infer_dtype == GET_SENSITIVE_DTYPE() == torch.bfloat16
        self._fused_adaln_backend = None
        if cuda_bf16 and not self.use_lora_consumer and self.hidden_size == 5376 and config.get("rms_type", "torch_native") == "rmsnorm-triton":
            from lightx2v.models.networks.minimax_h3.infer.fused_adaln import fused_adaln

            self._adaln = fused_adaln
        elif not self.use_lora_consumer and self.infer_dtype == GET_SENSITIVE_DTYPE() and self.infer_dtype in (torch.bfloat16, torch.float16):
            from lightx2v_platform.ops.norm import get_fused_adaln_backend

            self._fused_adaln_backend = get_fused_adaln_backend()
        if config.get("seq_parallel", False):
            self.seq_p_group = config["device_mesh"].get_group(mesh_dim="seq_p")
            parallel = config["parallel"]
            quant_scheme = parallel.get("seq_p_quant_scheme")
            if quant_scheme not in (None, "fp8", "fp4"):
                raise ValueError(f"Unknown seq_p_quant_scheme={quant_scheme!r}")
            self.ulysses_kwargs = dict(
                prepost_backend=parallel.get("seq_p_prepost_backend", "torch"),
                a2a_backend=parallel.get("seq_p_a2a_backend", "torch"),
                quant_scheme=quant_scheme,
                tensor_fusion=parallel.get("seq_p_tensor_fusion", False),
                head_parallel=parallel.get("seq_p_head_parallel", False),
                head_parallel_group_size=parallel.get("seq_p_head_parallel_group_size"),
            )
            use_ipc = self.ulysses_kwargs["a2a_backend"] == "cuda_ipc"
            self.fuse_ipc_qkv = use_ipc and cuda_bf16 and self.use_fused_qkv_norm_rope and self.qkv_norm_rope_type == "triton" and config.get("rope_compute_dtype", "fp32") == "bf16"
        else:
            self.seq_p_group = None
        self.infer_func = self.infer_without_offload
        self.use_adaln_cache = bool(config.get("use_adaln_cache", False))
        self._current_adaln_tables = None
        if self.use_adaln_cache:
            self._adaln_cache, self._norm_out_cache = load_persistent_adaln_cache(config, AI_DEVICE)
        self.init_compile(config)

    def _gather_tp_last_dim(self, tensor):
        if self.tp_size == 1:
            return tensor
        gathered = [torch.empty_like(tensor) for _ in range(self.tp_size)]
        dist.all_gather(gathered, tensor.contiguous(), group=self.tp_group)
        return torch.cat(gathered, dim=-1)

    def project_qkv(self, weights, hidden_states):
        """Project QKV before normalization and sequence exchange."""
        if self.use_fused_qkv:
            if weights.has_fused_qkv:
                return weights.project_fused_qkv(hidden_states)
            _warn_fused_qkv_fallback_once()
        return weights.to_q.apply(hidden_states), weights.to_k.apply(hidden_states), weights.to_v.apply(hidden_states)

    def _prepare_qkv(self, weights, hidden_states, rotary_emb):
        """Project QKV and return Q/K with normalization and RoPE applied."""
        return self._apply_qk_norm_rope(weights, rotary_emb, *self.project_qkv(weights, hidden_states))

    def _apply_qk_norm_rope(self, weights, rotary_emb, q, k, v):
        if self.use_fused_qkv_norm_rope and rotary_emb is not None:
            fused = self.qkv_norm_rope.apply(q, k, v, weights.norm_q, weights.norm_k, weights.rope, rotary_emb)
            if fused is not None:
                return fused
            _warn_qkv_norm_rope_fallback_once(self.qkv_norm_rope_type)

        shape = (q.shape[0], self.num_heads, self.head_dim)
        q = weights.norm_q.apply(q.view(shape))
        k = weights.norm_k.apply(k.view(shape))
        v = v.view(shape)

        if rotary_emb is not None:
            q, k = weights.rope.apply(
                q,
                k,
                rotary_emb,
                rotary_dim=rotary_emb[0].shape[-1],
            )
        return q, k, v

    def _parallel_attention(self, weights, pre_infer_out, q, k, v):
        rotary_emb = pre_infer_out.rotary_emb
        if self.fuse_ipc_qkv and rotary_emb is not None:
            shape = (self.num_heads, self.head_dim)
            q, k, v = q.unflatten(-1, shape), k.unflatten(-1, shape), v.unflatten(-1, shape)
            transform = partial(fused_qkv.pack_ulysses_qkv, weights, rotary_emb)
        else:
            q, k, v = self._apply_qk_norm_rope(weights, rotary_emb, q, k, v)
            transform = None
        out, _ = weights.calculate_parallel.apply(
            q=q,
            k=k,
            v=v,
            qkv_transform=transform,
            attention_module=weights.calculate,
            seq_p_group=self.seq_p_group,
            valid_seq_len=pre_infer_out.sequence_parallel_state.valid_seq_len,
            attention_kwargs=dict(causal=False, scheduler=self.scheduler, block_idx=self.block_idx),
            **self.ulysses_kwargs,
        )
        return out

    def _attention(self, weights, hidden_states, pre_infer_out, base_out=None):
        if pre_infer_out.sequence_parallel_state is None:
            q, k, v = self._prepare_qkv(weights, hidden_states, pre_infer_out.rotary_emb)
            seq_len = q.shape[0]
            out = weights.calculate.apply(
                q=q,
                k=k,
                v=v,
                cu_seqlens_q=pre_infer_out.cu_seqlens,
                cu_seqlens_kv=pre_infer_out.cu_seqlens,
                max_seqlen_q=seq_len,
                max_seqlen_kv=seq_len,
                causal=False,
                scheduler=self.scheduler,
                block_idx=self.block_idx,
            )
        else:
            q, k, v = self.project_qkv(weights, hidden_states)
            out = self._parallel_attention(weights, pre_infer_out, q, k, v)
        out = out.to(self.infer_dtype)
        return project_parts(weights.to_out, out, base_out) if self.use_lora_consumer else weights.to_out.apply(out)

    def _ff(self, weights, hidden_states, base_in=None, base_out=None):
        if self.use_lora_consumer:
            parts = project_parts(weights.in_proj, hidden_states, base_in)
            if weights.out_proj.has_lora_branch:
                return project_parts(weights.out_proj, swiglu_consumer(parts), base_out)
            # Without an output adapter, retain the backend's fused activation
            # quantizer and its rounding order.
            value, gate = parts.materialize().chunk(2, dim=-1)
            return ProjectionParts(weights.apply_swiglu(value, gate))
        value, gate = weights.in_proj.apply(hidden_states).chunk(2, dim=-1)
        return weights.apply_swiglu(value, gate)

    @staticmethod
    def _modulated_norm(norm, hidden_states, shift, scale, indices):
        return indexed_affine(norm.apply(hidden_states), scale, shift, indices, modulate=True)

    def _adaln(self, norm, hidden_states, shift, scale, indices, branch=None, gate=None):
        if self._fused_adaln_backend is not None and not torch.compiler.is_compiling():
            fused = self._fused_adaln_backend.try_fused_adaln(norm, hidden_states, shift, scale, indices, branch=branch, gate=gate)
            if fused is not None:
                return fused
        if branch is not None:
            hidden_states = gated_residual_consumer(branch, hidden_states, gate, indices)
        return hidden_states, self._modulated_norm(norm, hidden_states, shift, scale, indices)

    def infer_block(self, weights, hidden_states, pre_infer_out, modulation=None, base_projections=None):
        # Keep the Python cache lookup outside the compiled block.
        if modulation is None:
            modulation = self._compute_adaln_table(weights, pre_infer_out)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation.chunk(6, dim=-1)
        indices = pre_infer_out.adaln_indices

        hidden_states, normed = self._adaln(weights.norm1, hidden_states, shift_msa, scale_msa, indices)
        attention = self._attention(weights.attn, normed, pre_infer_out, base_projections[0]) if self.use_lora_consumer else self._attention(weights.attn, normed, pre_infer_out)
        hidden_states, normed = self._adaln(weights.norm2, hidden_states, shift_mlp, scale_mlp, indices, attention, gate_msa)
        feed_forward = self._ff(weights.ff, normed, *base_projections[1:]) if self.use_lora_consumer else self._ff(weights.ff, normed)
        return gated_residual_consumer(feed_forward, hidden_states, gate_mlp, indices)

    def _compute_adaln_table(self, weights, pre_infer_out):
        # ADALN CACHE SYNC: This projection is reproduced by the offline builder.
        # Keep the offline AdaLN cache builder and its tests aligned with changes
        # to activation placement, dtype, projection, gather, or reshape.
        # Activation is evaluated in fp32, then cast to the inference dtype
        # immediately before the (possibly quantized) AdaLN projection.
        if pre_infer_out.temb is None:
            raise RuntimeError("MiniMax-H3 timestep embedding is missing")
        modulation = weights.adaln.apply(F.silu(pre_infer_out.temb).to(self.infer_dtype))
        modulation = self._gather_tp_last_dim(modulation)
        return modulation.view(-1, 6 * self.hidden_size)

    def _clear_adaln_cache(self):
        self._current_adaln_tables = None

    def _prepare_adaln_cache(self, pre_infer_out):
        current_timesteps = tuple(self.scheduler.unique_timesteps_cpu.tolist())
        cached_tables = self._adaln_cache.get(current_timesteps)
        norm_out_modulation = self._norm_out_cache.get(current_timesteps)
        if cached_tables is None or norm_out_modulation is None:
            self._clear_adaln_cache()
            pre_infer_out.norm_out_modulation = None
            raise KeyError(f"Persistent MiniMax-H3 AdaLN cache has no entry for timesteps {current_timesteps}")
        self._current_adaln_tables = cached_tables
        pre_infer_out.norm_out_modulation = norm_out_modulation

    def _get_cached_adaln(self, block_index):
        if self._current_adaln_tables is None:
            raise RuntimeError("Persistent MiniMax-H3 AdaLN cache was not prepared")
        return self._current_adaln_tables[block_index]

    def run_block(self, block_idx, block, hidden_states, pre_infer_out):
        adaln_table = self._get_cached_adaln(block_idx) if self.use_adaln_cache else None
        # Keep Python views outside Dynamo; refresh after offload/switching so
        # each view shares the current tensors without mutating the LoRA branch.
        base_projections = None
        if self.use_lora_consumer:
            projections = (block.attn.to_out, block.ff.in_proj, block.ff.out_proj)
            base_projections = tuple(base_projection(module) if module.has_lora_branch else None for module in projections)
        return super().run_block(block_idx, block, hidden_states, pre_infer_out, adaln_table, base_projections)

    def infer_without_offload(self, blocks, hidden_states, pre_infer_out):
        for block_index, block in enumerate(blocks):
            self.block_idx = block_index
            hidden_states = self.run_block(block_index, block, hidden_states, pre_infer_out)
        return hidden_states

    def infer(self, block_weights, pre_infer_out):
        if self.use_adaln_cache:
            self._prepare_adaln_cache(pre_infer_out)
        return self.infer_func(block_weights.blocks, pre_infer_out.hidden_states, pre_infer_out)
