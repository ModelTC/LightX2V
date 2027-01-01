import os

import torch
import torch.nn.functional as F
from loguru import logger

from lightx2v.common.flashinfer_autotune import flashinfer_autotune
from lightx2v.models.networks.neopp.infer.moe_fi_autotune import (
    MOE_FI_FORCE_RETUNE_ENV,
    MoeFiAutotune,
)

try:
    from magi_compiler import magi_compile
except ImportError:
    magi_compile = None

from lightx2v.common.magi_custom_op_mode import configure_dynamo_for_magi_compile
from lightx2v.common.transformer_infer.transformer_infer import BaseTransformerInfer
from lightx2v.models.networks.neopp.infer.gen_loop import generation_layers, hy4_readout, ihc_read, ihc_write
from lightx2v.models.networks.neopp.infer.kv_cache_manager import KVCacheManager

# Register neopp::kv_update as a PyTorch custom op via torch.library.
# We use torch.library (define + impl) instead of magi_register_custom_op
# because the latter internally calls torch.library.custom_op, which has
# a known extra dispatch overhead when mutates_args is set (PyTorch #139500).
# torch.library.define + impl does not suffer from this overhead.
_LIB = torch.library.Library("neopp", "FRAGMENT")
_LIB.define("kv_update(Tensor kv_buf, int layer_idx, Tensor key_states, Tensor value_states) -> (Tensor, Tensor)")


def _kv_update_eager(kv_buf, layer_idx, key_states, value_states):
    past_seq = kv_buf.shape[2] - key_states.shape[0]
    end = past_seq + key_states.shape[0]
    kv_buf[layer_idx, 0, past_seq:end] = key_states
    kv_buf[layer_idx, 1, past_seq:end] = value_states
    return kv_buf[layer_idx, 0, :end], kv_buf[layer_idx, 1, :end]


@torch.library.impl(_LIB, "kv_update", "CUDA")
def _kv_update_cuda(kv_buf, layer_idx, key_states, value_states):
    return _kv_update_eager(kv_buf, layer_idx, key_states, value_states)


@torch.library.impl(_LIB, "kv_update", "CompositeExplicitAutograd")
def _kv_update_composite(kv_buf, layer_idx, key_states, value_states):
    """Portable correctness implementation used by Ascend/PrivateUse1 and CPU.

    CUDA keeps its dedicated dispatch entry above.  The composite implementation
    only uses ordinary PyTorch indexing/copy operations, which torch_npu lowers
    for NPU tensors without requiring a CUDA-only custom kernel.
    """
    return _kv_update_eager(kv_buf, layer_idx, key_states, value_states)


@torch.library.register_fake("neopp::kv_update")
def _kv_update_meta(kv_buf, layer_idx, key_states, value_states):
    return (
        torch.empty_like(kv_buf[layer_idx, 0]),
        torch.empty_like(kv_buf[layer_idx, 1]),
    )


# Tell MagiCompiler to split the FX graph at neopp::kv_update so that
# Inductor does not try to fuse the slice-scatter with surrounding ops.
try:
    from magi_compiler.config import get_compile_config

    _SPLITTING_OP_NAME = "neopp::kv_update"
    if _SPLITTING_OP_NAME not in get_compile_config().splitting_ops:
        get_compile_config().splitting_ops.append(_SPLITTING_OP_NAME)
except ImportError:
    pass


class NeoppTransformerInfer(BaseTransformerInfer, torch.nn.Module):
    __constants__ = ["num_layers", "num_heads", "num_kv_heads", "head_dim"]

    def __init__(self, config):
        torch.nn.Module.__init__(self)
        self.config = config
        llm_config = config["llm_config"]
        self.num_layers = llm_config["num_hidden_layers"]
        self.generation_layers = generation_layers(llm_config)
        self.hc_streams = llm_config.get("hc_streams", 0)
        self._ihc_read, self._ihc_write = ihc_read, ihc_write
        if config.get("use_triton_ihc", False):
            if self.hc_streams != 2 or llm_config.get("hc_type") != "ihc":
                raise ValueError("use_triton_ihc requires two-stream iHC")
            from lightx2v.models.networks.neopp.infer import ihc_triton

            self._ihc_read, self._ihc_write = ihc_triton.read, ihc_triton.write
        if llm_config.get("loop_split") is not None:
            logger.info(f"NeoPP generation: {self.num_layers} physical layers, {len(self.generation_layers)} layer calls, split={llm_config['loop_split']}, hc={llm_config.get('hc_type', 'none')}")
        self.hidden_size = llm_config["hidden_size"]
        self.num_heads = llm_config["num_attention_heads"]
        self.num_kv_heads = llm_config["num_key_value_heads"]
        self.head_dim = llm_config["head_dim"]
        self.num_key_value_groups = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim**-0.5
        self.hf_dense_fa2_limit = int(config.get("hf_generation_dense_fa2_max_tokens", 0))
        if self.hf_dense_fa2_limit > 0:
            if config.get("attn_type") != "flash_attn2" or config.get("seq_parallel", False):
                raise ValueError("HF dense FA2 requires flash_attn2 and non-sequence-parallel execution")
            from flash_attn import flash_attn_func

            self._hf_dense_fa2 = flash_attn_func
        self.use_triton_qknorm_rope = config.get("use_triton_qknorm_rope", True)
        self.version = config.get("version", "moe")
        # Conv "pixel head" variant. patch_size/merge_size mirror NeoppPreInfer so the
        # conv head can reshape tokens -> 2D map and re-patchify back to token space.
        self.use_pixel_head = config.get("use_pixel_head", False)
        self.patch_size = config.get("patch_size", 16)
        self.merge_size = 1 if self.config.get("gen_image_arch") == "patch2d16" else 2
        self.fi_moe_autotune = MoeFiAutotune.from_neopp_config(config)
        if self.version == "moe":
            self.num_experts_per_tok = llm_config["num_experts_per_tok"]
            self.norm_topk_prob = llm_config.get("norm_topk_prob", True)
            moe_backend = config.get("moe_backend", "flashinfer")
            logger.info(f"NeoPP MoE backend: {moe_backend}")
            self._mlp_forward = self._sparse_moe
            if self.fi_moe_autotune.enabled:
                if flashinfer_autotune is None:
                    raise RuntimeError("moe_flashinfer_setting.autotune=true but flashinfer MoE autotuner is not available")
                logger.info(
                    f"NeoPP flashinfer MoE autotune enabled "
                    f"(cache={self.fi_moe_autotune.cache_path}, "
                    f"tune_max_num_tokens={self.fi_moe_autotune.tune_max_num_tokens}, "
                    f"{MOE_FI_FORCE_RETUNE_ENV}={os.environ.get(MOE_FI_FORCE_RETUNE_ENV, '0')})"
                )
        else:
            self._mlp_forward = self._dense_mlp
        if self.config.get("seq_parallel", False):
            self.seq_p_group = self.config.get("device_mesh").get_group(mesh_dim="seq_p")
            parallel_config = self.config["parallel"]
            self.seq_p_prepost_backend = parallel_config.get("seq_p_prepost_backend", "torch")
            self.seq_p_a2a_backend = parallel_config.get("seq_p_a2a_backend", "torch")
            self.seq_p_quant_scheme = parallel_config.get("seq_p_quant_scheme")
            if self.seq_p_quant_scheme is not None and self.seq_p_quant_scheme not in ("fp8", "fp4"):
                raise ValueError(f"Unknown seq_p_quant_scheme={self.seq_p_quant_scheme!r}; expected None, 'fp8', or 'fp4'.")
            self.seq_p_tensor_fusion = parallel_config.get("seq_p_tensor_fusion", False)
            self.enable_head_parallel = parallel_config.get("seq_p_head_parallel", False)
        else:
            self.seq_p_group = None
            self.seq_p_prepost_backend = "torch"
            self.seq_p_a2a_backend = "torch"
            self.seq_p_quant_scheme = None
            self.seq_p_tensor_fusion = False
            self.enable_head_parallel = False
        self.kv_cache = KVCacheManager()

        # MagiCompiler enable/disable switch
        self.use_magi_compile = config.get("use_magi_compile", False)
        if self.use_magi_compile and magi_compile is None:
            logger.warning("use_magi_compile=True but magi_compiler is not available, using eager mode")
            self.use_magi_compile = False
        if self.use_magi_compile:
            configure_dynamo_for_magi_compile()
            if self.version == "moe":
                logger.info("Using Magi Compile (per-layer attention, MoE FFN runs eager)")
            else:
                logger.info("Using Magi Compile (per-layer attn + FFN)")

    @torch.no_grad()
    def infer(self, weights, pre_infer_out, inputs):
        pass_key = "cond" if self.scheduler.infer_condition else "uncond"
        past_key_values = inputs[f"past_key_values_{pass_key}"]  # [layers, 2, past_seq, num_kv_heads, head_dim]
        cos_sin = inputs[f"cos_sin_{pass_key}"]
        hidden_states = pre_infer_out.image_embeds.squeeze(0)  # [seq, hidden]

        hidden_states = self.infer_without_offload(weights.blocks, hidden_states, cos_sin, past_key_values, inputs.get("generation_layers"))

        hidden_states = weights.norm_mot_gen.apply(hidden_states)
        hidden_states = self._fm_head(weights.fm_head, hidden_states, pre_infer_out.token_h, pre_infer_out.token_w)
        return hidden_states.unsqueeze(0)

    def infer_without_offload(self, blocks, hidden_states, cos_sin, past_key_values, layers=None):
        seq_len_q = hidden_states.shape[0]
        kvcache_len = past_key_values.shape[2]

        # Allocate the KV buffer fresh each step so Dynamo sees it as a local
        # tensor inside the compiled region.
        self.kv_cache.clear()
        self.kv_cache.prepare(past_key_values, seq_len_q)

        kv_buf = self.kv_cache._kv_buf
        if layers is None:
            layers = self.generation_layers
        for layer_idx in layers:
            # A repeated core layer overwrites only the query tail in its
            # physical KV slot; each pass attends to the same immutable prefix.
            block_weight = blocks[layer_idx]
            if hasattr(block_weight, "hc_attn_mot_gen"):
                hidden_states = self._decoder_layer_ihc(block_weight, layer_idx, hidden_states, cos_sin, kv_buf)
            else:
                if hasattr(block_weight, "hc_readout_mot_gen"):
                    hidden_states = hy4_readout(hidden_states, block_weight.hc_readout_mot_gen)
                hidden_states = self._decoder_layer(block_weight, layer_idx, hidden_states, cos_sin, kv_buf)
        return hidden_states

    def _decoder_layer_ihc(self, block, layer_idx, states, cos_sin, kv_buf):
        if states.ndim == 2:
            states = states.unsqueeze(-2).expand(-1, self.hc_streams, -1)
        read, post = self._ihc_read(states, block.hc_attn_mot_gen)
        normed = block.input_layernorm_mot_gen.apply(read)
        update = self._self_attn(block.self_attn, layer_idx, normed, cos_sin, kv_buf)
        states = self._ihc_write(states, update, post)
        read, post = self._ihc_read(states, block.hc_ffn_mot_gen)
        normed = block.post_attention_layernorm_mot_gen.apply(read)
        update = self._mlp_forward(block.mlp_mot_gen, normed)
        return self._ihc_write(states, update, post)

    if magi_compile is not None:

        def _magi_config_patch(c):
            return c.model_copy(
                update={
                    "disable_cache": True,
                }
            )

        @magi_compile(
            dynamic_arg_dims={
                "hidden_states": 0,
                "kv_buf": 2,
                "cos_t": 1,
                "sin_t": 1,
                "cos_h": 1,
                "sin_h": 1,
                "cos_w": 1,
                "sin_w": 1,
            },
            config_patch=_magi_config_patch,
        )
        def _decoder_layer_attn_magi(
            self,
            block_weight,
            layer_idx,
            hidden_states,
            cos_t,
            sin_t,
            cos_h,
            sin_h,
            cos_w,
            sin_w,
            kv_buf,
        ):
            cos_sin = (cos_t, sin_t, cos_h, sin_h, cos_w, sin_w)
            return self._decoder_layer_attn(block_weight, layer_idx, hidden_states, cos_sin, kv_buf)

        @magi_compile(
            dynamic_arg_dims={"hidden_states": 0},
            config_patch=_magi_config_patch,
        )
        def _decoder_layer_ffn_magi(self, block_weight, hidden_states):
            return self._decoder_layer_ffn(block_weight, hidden_states)

    def _decoder_layer_attn(self, block_weight, layer_idx, hidden_states, cos_sin, kv_buf=None):
        residual = hidden_states
        hidden_states = block_weight.input_layernorm_mot_gen.apply(hidden_states)
        hidden_states = self._self_attn(block_weight.self_attn, layer_idx, hidden_states, cos_sin, kv_buf)
        return residual + hidden_states

    def _decoder_layer_ffn(self, block_weight, hidden_states):
        residual = hidden_states
        gen_hidden = block_weight.post_attention_layernorm_mot_gen.apply(hidden_states)
        gen_hidden = self._mlp_forward(block_weight.mlp_mot_gen, gen_hidden)
        return residual + gen_hidden

    # @ProfilingContext4DebugL1("Decoder Layer")
    def _decoder_layer(self, block_weight, layer_idx, hidden_states, cos_sin, kv_buf=None):
        if self.use_magi_compile:
            cos_t, sin_t, cos_h, sin_h, cos_w, sin_w = cos_sin
            hidden_states = self._decoder_layer_attn_magi(
                block_weight,
                layer_idx,
                hidden_states,
                cos_t,
                sin_t,
                cos_h,
                sin_h,
                cos_w,
                sin_w,
                kv_buf,
            )
            if self.version == "moe":
                return self._decoder_layer_ffn(block_weight, hidden_states)
            return self._decoder_layer_ffn_magi(block_weight, hidden_states)

        hidden_states = self._decoder_layer_attn(block_weight, layer_idx, hidden_states, cos_sin, kv_buf)
        return self._decoder_layer_ffn(block_weight, hidden_states)

    # @ProfilingContext4DebugL1("Self Attn")
    def _self_attn(self, attn_w, layer_idx, hidden_states, cos_sin, kv_buf=None):
        query_states = attn_w.q_proj_mot_gen.apply(hidden_states)
        query_states = query_states.view(-1, self.num_heads, self.head_dim)  # [seq, num_heads, head_dim]

        key_states = attn_w.k_proj_mot_gen.apply(hidden_states)
        key_states = key_states.view(-1, self.num_kv_heads, self.head_dim)  # [seq, num_kv_heads, head_dim]

        if self.use_triton_qknorm_rope:
            # Triton fused path: dual-RMSNorm + 3D Neox-RoPE in one kernel launch (in-place).
            attn_w.qk_norm.apply(query_states, key_states, cos_sin)
        else:
            used_platform_kernel = False
            if not torch.compiler.is_compiling() and query_states.dtype == hidden_states.dtype and key_states.dtype == hidden_states.dtype:
                from lightx2v_platform.ops.rope import get_qk_norm_3drope_backend

                backend = get_qk_norm_3drope_backend()
                if backend is not None:
                    used_platform_kernel = backend.try_fused_qk_norm_3drope_from_norms(
                        query_states,
                        key_states,
                        attn_w.q_norm_mot_gen,
                        attn_w.q_norm_hw_mot_gen,
                        attn_w.k_norm_mot_gen,
                        attn_w.k_norm_hw_mot_gen,
                        cos_sin,
                        hf_generation_bf16=bool(self.config.get("hf_generation_bf16", False)),
                    )
            if not used_platform_kernel:
                # Pure torch path: expanded dual-RMSNorm + 3D Neox-RoPE.
                query_states, key_states = self._qk_norm_rope_torch(attn_w, query_states, key_states, cos_sin, hidden_states.dtype)

        value_states = attn_w.v_proj_mot_gen.apply(hidden_states)
        value_states = value_states.view(-1, self.num_kv_heads, self.head_dim)  # [seq, num_kv_heads, head_dim]

        if kv_buf is None:
            kv_buf = self.kv_cache._kv_buf

        # Custom op: forces MagiCompiler to split the FX graph at this op,
        # isolating the slice-scatter from the surrounding compiled regions.
        key_states, value_states = torch.ops.neopp.kv_update(kv_buf, layer_idx, key_states, value_states)

        attn_output = self._compute_attn(attn_w, query_states, key_states, value_states)

        attn_output = attn_w.o_proj_mot_gen.apply(attn_output)
        return attn_output

    def _qk_norm_rope_torch(self, attn_w, query_states, key_states, cos_sin, out_dtype):
        """Pure-torch dual-RMSNorm + 3D Neox-RoPE for Q and K.

        Equivalent to the triton fused_qk_norm_3drope kernel.
        head_dim layout (input and output): [t_h1 | t_h2 | h_h1 | h_h2 | w_h1 | w_h2]
          where half=head_dim//2, quarter=half//2, eighth=quarter//2.

        cos_t : [1, seq, half]    (cat(freqs_t, freqs_t); unique part is [:quarter])
        cos_h : [1, seq, quarter] (cat(freqs_h, freqs_h); unique part is [:eighth])
        cos_w : [1, seq, quarter] (cat(freqs_w, freqs_w); unique part is [:eighth])
        """
        cos_t, sin_t, cos_h, sin_h, cos_w, sin_w = cos_sin
        if self.config.get("hf_generation_bf16", False):
            # HF Qwen rounds each rotary product to BF16 before adding them.
            # Keep cos/sin in the projection dtype, matching Qwen3RotaryEmbedding.
            def rotate(x, c, s):
                first, second = x.chunk(2, dim=-1)
                return x * c.transpose(0, 1) + torch.cat((-second, first), dim=-1) * s.transpose(0, 1)

            def norm_rope(x, norm_t, norm_hw):
                xt, xhw = x.chunk(2, dim=-1)
                h, w = norm_hw.apply(xhw).chunk(2, dim=-1)
                return torch.cat((rotate(norm_t.apply(xt), cos_t, sin_t), rotate(h, cos_h, sin_h), rotate(w, cos_w, sin_w)), dim=-1)

            return norm_rope(query_states, attn_w.q_norm_mot_gen, attn_w.q_norm_hw_mot_gen), norm_rope(key_states, attn_w.k_norm_mot_gen, attn_w.k_norm_hw_mot_gen)

        half = self.head_dim // 2
        quarter = self.head_dim // 4
        eighth = self.head_dim // 8

        # Extract the unique (non-repeated) half of each cos/sin; unsqueeze for head broadcast.
        c_t = cos_t.squeeze(0)[:, :quarter].unsqueeze(1).float()  # [seq, 1, quarter]
        s_t = sin_t.squeeze(0)[:, :quarter].unsqueeze(1).float()
        c_h = cos_h.squeeze(0)[:, :eighth].unsqueeze(1).float()  # [seq, 1, eighth]
        s_h = sin_h.squeeze(0)[:, :eighth].unsqueeze(1).float()
        c_w = cos_w.squeeze(0)[:, :eighth].unsqueeze(1).float()  # [seq, 1, eighth]
        s_w = sin_w.squeeze(0)[:, :eighth].unsqueeze(1).float()

        def _norm_rope(x, norm_t, norm_hw):
            x_t = norm_t.apply(x[..., :half])  # RMSNorm t-segment  → [seq, heads, half]
            x_hw = norm_hw.apply(x[..., half:])  # RMSNorm hw-segment → [seq, heads, half]
            x_t_h1, x_t_h2 = x_t[..., :quarter].float(), x_t[..., quarter:].float()
            x_h = x_hw[..., :quarter]
            x_w = x_hw[..., quarter:]
            x_h_h1, x_h_h2 = x_h[..., :eighth].float(), x_h[..., eighth:].float()
            x_w_h1, x_w_h2 = x_w[..., :eighth].float(), x_w[..., eighth:].float()
            return torch.cat(
                [
                    x_t_h1 * c_t - x_t_h2 * s_t,
                    x_t_h2 * c_t + x_t_h1 * s_t,
                    x_h_h1 * c_h - x_h_h2 * s_h,
                    x_h_h2 * c_h + x_h_h1 * s_h,
                    x_w_h1 * c_w - x_w_h2 * s_w,
                    x_w_h2 * c_w + x_w_h1 * s_w,
                ],
                dim=-1,
            ).to(out_dtype)

        query_states = _norm_rope(query_states, attn_w.q_norm_mot_gen, attn_w.q_norm_hw_mot_gen)
        key_states = _norm_rope(key_states, attn_w.k_norm_mot_gen, attn_w.k_norm_hw_mot_gen)
        return query_states, key_states

    # @ProfilingContext4DebugL1("Compute Attn")
    def _compute_attn(self, attn_w, query_states, key_states, value_states):
        # All sequence-related scalars are derived from tensor shapes so that
        # Dynamo can trace them as symbolic ints instead of reading them from
        # self._xxx attributes (which would create graph breaks).
        seq_len_q = query_states.shape[0]
        seq_len_k = key_states.shape[0]

        if self.config.get("seq_parallel", False):
            kvcache_len = seq_len_k - seq_len_q
            attn_output, aux_attn_output = attn_w.cross_attn_parallel.apply(
                q=query_states,
                k=key_states[kvcache_len:],
                v=value_states[kvcache_len:],
                aux_k=key_states[:kvcache_len],
                aux_v=value_states[:kvcache_len],
                attention_module=attn_w.cross_attn,
                seq_p_group=self.seq_p_group,
                prepost_backend=self.seq_p_prepost_backend,
                a2a_backend=self.seq_p_a2a_backend,
                quant_scheme=self.seq_p_quant_scheme,
                tensor_fusion=self.seq_p_tensor_fusion,
                head_parallel=self.enable_head_parallel,
                aux_first=True,
                attention_kwargs={},
            )
            if aux_attn_output is not None:
                raise RuntimeError("NeoPP q-only cached-prefix attention received an unexpected auxiliary output.")
        elif 0 < seq_len_k <= self.hf_dense_fa2_limit:
            # Match the checkpoint's single-batch FA2 route only within the
            # configured bound. Retain the upstream long-KV fallback outside it.
            attn_output = self._hf_dense_fa2(
                query_states.unsqueeze(0),
                key_states.unsqueeze(0),
                value_states.unsqueeze(0),
                softmax_scale=self.scaling,
                causal=False,
            ).reshape(seq_len_q, -1)
        else:
            attn_output = attn_w.cross_attn.apply(
                q=query_states,
                k=key_states,
                v=value_states,
                cu_seqlens_q=torch.tensor([0, seq_len_q], dtype=torch.int32),
                cu_seqlens_kv=torch.tensor([0, seq_len_k], dtype=torch.int32),
                max_seqlen_q=seq_len_q,
                max_seqlen_kv=seq_len_k,
            )
        return attn_output

    def _moe_route(self, moe_w, hidden_states):
        router_logits = moe_w.gate.apply(hidden_states)
        if self.norm_topk_prob:
            routing_weights, selected_experts = torch.topk(router_logits, self.num_experts_per_tok, dim=-1, sorted=False)
            routing_weights = F.softmax(routing_weights.float(), dim=-1)
        else:
            routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
            routing_weights, selected_experts = torch.topk(routing_weights, self.num_experts_per_tok, dim=-1)
        return selected_experts, routing_weights

    # @ProfilingContext4DebugL1("Sparse MoE")
    def _sparse_moe(self, moe_w, hidden_states):
        selected_experts, routing_weights = self._moe_route(moe_w, hidden_states)
        return moe_w.fused_moe.apply(hidden_states, selected_experts, routing_weights)

    # @ProfilingContext4DebugL1("FM Head")
    def _fm_head(self, fm_head_w, hidden_states, token_h=None, token_w=None):
        if self.use_pixel_head:
            return self._fm_head_pixel(fm_head_w, hidden_states, token_h, token_w)
        hidden_states = fm_head_w.fm_head_0.apply(hidden_states)
        hidden_states = F.gelu(hidden_states)
        hidden_states = fm_head_w.fm_head_2.apply(hidden_states)
        return hidden_states

    def _fm_head_pixel(self, fm_head_w, hidden_states, token_h, token_w):
        """Conv "pixel head" (ConvDecoder): decode token hidden states directly to RGB
        pixels via PixelShuffle + Conv2d, then re-patchify to the [L, patch_dim] token
        space so the downstream v_pred / Euler / unpatchify path stays unchanged.

        hidden_states: [L, hidden] with L == token_h * token_w in row-major order.
        (Assumes non seq-parallel: full token sequence present on this rank.)
        """
        # [L, hidden] -> [1, hidden, token_h, token_w]
        x = hidden_states.view(token_h, token_w, -1).permute(2, 0, 1).unsqueeze(0).contiguous()
        if self.config.get("gen_image_arch") == "patch2d16":
            x = F.silu(fm_head_w.conv0.apply(x))
            x = F.silu(fm_head_w.conv1.apply(F.pixel_shuffle(x, 2)))
            x = F.silu(fm_head_w.conv2.apply(F.pixel_shuffle(x, 2)))
            x = fm_head_w.to_rgb.apply(F.pixel_shuffle(x, 4))
            return self._patchify_pixels(x, self.patch_size).squeeze(0)
        # ConvDecoder: ps(2) -> conv1 -> gelu -> ps(2) -> conv2 -> ps(8) == x32 upsample
        x = F.pixel_shuffle(x, 2)
        x = fm_head_w.conv1.apply(x)
        x = F.gelu(x)
        x = F.pixel_shuffle(x, 2)
        x = fm_head_w.conv2.apply(x)
        x = F.pixel_shuffle(x, 8)  # [1, 3, H, W]
        # Re-patchify to [1, L, (patch_size*merge_size)**2 * 3], mirrors NeoppPreInfer.patchify
        x = self._patchify_pixels(x, self.patch_size * self.merge_size)
        return x.squeeze(0)

    @staticmethod
    def _patchify_pixels(images, patch_size):
        # images: [N, 3, H, W] -> [N, (H/ps)*(W/ps), ps*ps*3], row-major (h outer, w inner)
        h, w = images.shape[2] // patch_size, images.shape[3] // patch_size
        x = images.reshape(images.shape[0], 3, h, patch_size, w, patch_size)
        x = torch.einsum("nchpwq->nhwpqc", x)
        x = x.reshape(images.shape[0], h * w, patch_size * patch_size * 3)
        return x

    def _dense_mlp(self, mlp_w, hidden_states):
        up_states = mlp_w.up_proj.apply(hidden_states)
        gate_states = mlp_w.gate_proj.apply(hidden_states)
        intermediate_states = F.silu(gate_states) * up_states
        return mlp_w.down_proj.apply(intermediate_states)
