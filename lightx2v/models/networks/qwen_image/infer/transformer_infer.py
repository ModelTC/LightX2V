import os

import torch
import torch.nn.functional as F
from loguru import logger

from lightx2v.common.magi_custom_op_mode import configure_dynamo_for_magi_compile, set_magi_custom_op_mode
from lightx2v.common.transformer_infer.transformer_infer import BaseTransformerInfer
from lightx2v_platform.ops.norm import get_qwen_image_dit_backend

try:
    from magi_compiler import magi_compile
except ImportError:
    magi_compile = None


class QwenImageTransformerInfer(BaseTransformerInfer):
    def __init__(self, config):
        self.config = config
        self._cu_seqlens_cache = {}
        self.clean_cuda_cache = self.config.get("clean_cuda_cache", False)
        self.init_compile(config)

        self.use_magi_compile = config.get("use_magi_compile", False)
        if self.use_magi_compile and magi_compile is None:
            logger.warning("use_magi_compile=True but magi_compiler is not available, using eager mode")
            self.use_magi_compile = False
        set_magi_custom_op_mode(self.use_magi_compile)
        if self.use_magi_compile:
            configure_dynamo_for_magi_compile()
            logger.info("Using Magi Compile (split: pre-attn / cross-attn eager / post-attn)")
        self.infer_func = self.infer_calculating

        self.zero_cond_t = config.get("zero_cond_t", False)
        self.seq_parallel = config.get("seq_parallel", False)
        if self.seq_parallel:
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
        self.use_triton_modulate = config.get("modulate_type", "triton") == "triton"
        if self.use_triton_modulate:
            from .triton_ops import fuse_scale_shift_gate_select01_kernel, fuse_scale_shift_kernel

            self.modulate_func = fuse_scale_shift_kernel
            self.modulate_select_func = fuse_scale_shift_gate_select01_kernel
        else:
            self.modulate_func = lambda x, scale, shift: x * (1 + scale) + shift

    def set_scheduler(self, scheduler):
        self.scheduler = scheduler

    def reset_infer_states(self, blocks, pre_infer_out, infer_condition):
        if self.seq_parallel:
            return

        attention = blocks[0].compute_phases[2].calculate
        image = pre_infer_out.hidden_states
        length = image.shape[0] + pre_infer_out.encoder_hidden_states.shape[0]
        device = image.device if getattr(attention, "cu_seqlens_on_device", False) else torch.device("cpu")

        # Positive and negative prompts can alternate between two different lengths.
        cached = self._cu_seqlens_cache.get(infer_condition)
        if cached is None or cached[0] != length or cached[1].device != device:
            cached = (length, torch.tensor([0, length], dtype=torch.int32, device=device))
            self._cu_seqlens_cache[infer_condition] = cached
        self.cu_seqlens_qkv = cached[1]

    def _modulate(self, x, mod_params, index=None):
        """Apply modulation to input tensor"""
        # x: b l d, shift: b d, scale: b d, gate: b d
        shift, scale, gate = mod_params.chunk(3, dim=-1)

        if index is not None:
            # Assuming mod_params batch dim is 2*actual_batch (chunked into 2 parts)
            # So shift, scale, gate have shape [2*actual_batch, d]
            actual_batch = shift.size(0) // 2
            shift_0, shift_1 = (
                shift[:actual_batch],
                shift[actual_batch:],
            )  # each: [actual_batch, d]
            scale_0, scale_1 = scale[:actual_batch], scale[actual_batch:]
            gate_0, gate_1 = gate[:actual_batch], gate[actual_batch:]

            if self.use_triton_modulate:
                x, gate_result = self.modulate_select_func(
                    x,
                    scale0=scale_0,
                    shift0=shift_0,
                    gate0=gate_0,
                    scale1=scale_1,
                    shift1=shift_1,
                    gate1=gate_1,
                    index=index,
                )
                return x.squeeze(0), gate_result.squeeze(0)
            else:
                mask = (index == 0).unsqueeze(-1)  # [b, l, 1]
                shift_result = torch.where(mask, shift_0.unsqueeze(1), shift_1.unsqueeze(1))
                scale_result = torch.where(mask, scale_0.unsqueeze(1), scale_1.unsqueeze(1))
                gate_result = torch.where(mask, gate_0.unsqueeze(1), gate_1.unsqueeze(1))
                return self.modulate_func(x, scale_result, shift_result).squeeze(0), gate_result.squeeze(0)
        else:
            shift_result = shift.unsqueeze(0)
            scale_result = scale.unsqueeze(0)
            gate_result = gate.unsqueeze(0)
            return self.modulate_func(x, scale_result, shift_result).squeeze(0), gate_result.squeeze(0)

    def infer_img_qkv(
        self,
        img_attn_phase,
        hidden_states,
        temb_img_silu,
        img_freqs,
        img_positions,
        modulate_index=None,
    ):
        img_mod_params = img_attn_phase.img_mod.apply(temb_img_silu)
        img_mod1, img_mod2 = img_mod_params.chunk(2, dim=-1)
        qwen_backend = get_qwen_image_dit_backend()
        fused_mod = None
        if qwen_backend is not None and modulate_index is not None:
            fused_mod = qwen_backend.try_fused_layernorm_modulate_select01(
                img_attn_phase.img_norm1,
                hidden_states,
                img_mod1,
                modulate_index,
            )
        if fused_mod is not None:
            img_modulated, img_gate1 = fused_mod
            del fused_mod
        else:
            img_normed = img_attn_phase.img_norm1.apply(hidden_states)
            img_modulated, img_gate1 = self._modulate(img_normed, img_mod1, modulate_index)

        img_query = img_attn_phase.to_q.apply(img_modulated)
        img_key = img_attn_phase.to_k.apply(img_modulated)
        img_value = img_attn_phase.to_v.apply(img_modulated)

        # Reshape for multi-head attention
        img_query = img_query.unflatten(-1, (img_attn_phase.heads, -1))
        img_key = img_key.unflatten(-1, (img_attn_phase.heads, -1))
        img_value = img_value.unflatten(-1, (img_attn_phase.heads, -1))

        fused_qk = None
        if qwen_backend is not None:
            fused_qk = qwen_backend.try_fused_qk_rmsnorm_rope(
                img_attn_phase.norm_q,
                img_attn_phase.norm_k,
                img_attn_phase.rope,
                img_query,
                img_key,
                img_freqs,
                positions=img_positions,
            )
        if fused_qk is not None:
            img_query, img_key = fused_qk
            del fused_qk
        else:
            if img_attn_phase.norm_q is not None:
                img_query = img_attn_phase.norm_q.apply(img_query)
            if img_attn_phase.norm_k is not None:
                img_key = img_attn_phase.norm_k.apply(img_key)

            if img_positions is None:
                img_query, img_key = img_attn_phase.rope.apply(img_query, img_key, img_freqs)
            else:
                img_query, img_key = img_attn_phase.rope.apply(img_query, img_key, img_freqs, positions=img_positions)

        return img_query, img_key, img_value, img_gate1, img_mod2

    def infer_txt_qkv(self, txt_attn_phase, encoder_hidden_states, temb_txt_silu, txt_freqs, txt_positions):
        seq_txt = encoder_hidden_states.shape[0]

        txt_mod_params = txt_attn_phase.txt_mod.apply(temb_txt_silu)
        txt_mod1, txt_mod2 = txt_mod_params.chunk(2, dim=-1)
        txt_normed = txt_attn_phase.txt_norm1.apply(encoder_hidden_states)
        txt_modulated, txt_gate1 = self._modulate(txt_normed, txt_mod1)

        # Compute QKV for text stream (context projections)
        txt_query = txt_attn_phase.add_q_proj.apply(txt_modulated)
        txt_key = txt_attn_phase.add_k_proj.apply(txt_modulated)
        txt_value = txt_attn_phase.add_v_proj.apply(txt_modulated)

        # Reshape for multi-head attention
        txt_query = txt_query.unflatten(-1, (txt_attn_phase.heads, -1))
        txt_key = txt_key.unflatten(-1, (txt_attn_phase.heads, -1))
        txt_value = txt_value.unflatten(-1, (txt_attn_phase.heads, -1))

        qwen_backend = get_qwen_image_dit_backend()
        fused_qk = None
        if qwen_backend is not None:
            fused_qk = qwen_backend.try_fused_qk_rmsnorm_rope(
                txt_attn_phase.norm_added_q,
                txt_attn_phase.norm_added_k,
                txt_attn_phase.rope,
                txt_query,
                txt_key,
                txt_freqs,
                positions=txt_positions,
            )
        if fused_qk is not None:
            txt_query, txt_key = fused_qk
            del fused_qk
        else:
            if txt_attn_phase.norm_added_q is not None:
                txt_query = txt_attn_phase.norm_added_q.apply(txt_query)
            if txt_attn_phase.norm_added_k is not None:
                txt_key = txt_attn_phase.norm_added_k.apply(txt_key)

            if txt_positions is None:
                txt_query, txt_key = txt_attn_phase.rope.apply(txt_query, txt_key, txt_freqs)
            else:
                txt_query, txt_key = txt_attn_phase.rope.apply(txt_query, txt_key, txt_freqs, positions=txt_positions)

        return txt_query, txt_key, txt_value, seq_txt, txt_gate1, txt_mod2

    def infer_cross_attn(
        self,
        cross_attn_phase,
        seq_txt,
        img_query,
        img_key,
        img_value,
        txt_query,
        txt_key,
        txt_value,
        img_gate1,
        txt_gate1,
        hidden_states,
        encoder_hidden_states,
    ):
        if self.seq_parallel:
            img_attn_output, txt_attn_output = cross_attn_phase.calculate_parallel.apply(
                q=img_query,
                k=img_key,
                v=img_value,
                aux_q=txt_query,
                aux_k=txt_key,
                aux_v=txt_value,
                attention_module=cross_attn_phase.calculate,
                seq_p_group=self.seq_p_group,
                prepost_backend=self.seq_p_prepost_backend,
                a2a_backend=self.seq_p_a2a_backend,
                quant_scheme=self.seq_p_quant_scheme,
                tensor_fusion=self.seq_p_tensor_fusion,
                head_parallel=self.enable_head_parallel,
                aux_first=True,
                attention_kwargs={},
            )
            if txt_attn_output is None:
                raise RuntimeError("Qwen image joint attention expected a text auxiliary output.")
        else:
            joint_query = torch.cat([txt_query, img_query], dim=0)
            joint_key = torch.cat([txt_key, img_key], dim=0)
            joint_value = torch.cat([txt_value, img_value], dim=0)
            img_qkv_len = joint_query.shape[0]
            joint_hidden_states = cross_attn_phase.calculate.apply(
                q=joint_query,
                k=joint_key,
                v=joint_value,
                cu_seqlens_q=self.cu_seqlens_qkv,
                cu_seqlens_kv=self.cu_seqlens_qkv,
                max_seqlen_q=img_qkv_len,
                max_seqlen_kv=img_qkv_len,
            )
            txt_attn_output = joint_hidden_states[:seq_txt, :]
            img_attn_output = joint_hidden_states[seq_txt:, :]

        # Apply output projections
        img_attn_output = cross_attn_phase.to_out.apply(img_attn_output)
        txt_attn_output = cross_attn_phase.to_add_out.apply(txt_attn_output)

        # Apply attention gates and add residual (like in Megatron)
        hidden_states = hidden_states + img_gate1 * img_attn_output
        encoder_hidden_states = encoder_hidden_states + txt_gate1 * txt_attn_output

        return hidden_states, encoder_hidden_states

    def infer_ffn(
        self,
        ffn_phase,
        hidden_states,
        encoder_hidden_states,
        img_mod2,
        txt_mod2,
        modulate_index=None,
    ):
        """Apply second modulation and FFN to both streams (compute_phases[4])"""
        # Process image stream - norm2 + MLP
        qwen_backend = get_qwen_image_dit_backend()
        fused_mod2 = None
        if qwen_backend is not None and modulate_index is not None:
            fused_mod2 = qwen_backend.try_fused_layernorm_modulate_select01(
                ffn_phase.img_norm2,
                hidden_states,
                img_mod2,
                modulate_index,
            )
        if fused_mod2 is not None:
            img_modulated2, img_gate2 = fused_mod2
            del fused_mod2
        else:
            img_normed2 = ffn_phase.img_norm2.apply(hidden_states)
            img_modulated2, img_gate2 = self._modulate(img_normed2, img_mod2, modulate_index)
        img_mlp_output = F.gelu(ffn_phase.img_mlp_0.apply(img_modulated2.squeeze(0)), approximate="tanh")
        img_mlp_output = ffn_phase.img_mlp_2.apply(img_mlp_output)
        hidden_states = hidden_states + img_gate2 * img_mlp_output

        # Process text stream - norm2 + MLP
        txt_normed2 = ffn_phase.txt_norm2.apply(encoder_hidden_states)
        txt_modulated2, txt_gate2 = self._modulate(txt_normed2, txt_mod2)
        txt_mlp_output = F.gelu(ffn_phase.txt_mlp_0.apply(txt_modulated2.squeeze(0)), approximate="tanh")
        txt_mlp_output = ffn_phase.txt_mlp_2.apply(txt_mlp_output)
        encoder_hidden_states = encoder_hidden_states + txt_gate2 * txt_mlp_output

        # Clip to prevent overflow for fp16
        if encoder_hidden_states.dtype == torch.float16:
            encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)
        if hidden_states.dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)

        return encoder_hidden_states, hidden_states

    def infer_block_pre_attn(
        self,
        img_attn_phase,
        txt_attn_phase,
        hidden_states,
        encoder_hidden_states,
        temb_img_silu,
        temb_txt_silu,
        img_freqs,
        txt_freqs,
        img_positions,
        txt_positions,
        modulate_index=None,
    ):
        """Norm1 + modulate + QKV (+ RoPE); hidden_states unchanged for cross-attn residual."""
        img_query, img_key, img_value, img_gate1, img_mod2 = self.infer_img_qkv(
            img_attn_phase=img_attn_phase,
            hidden_states=hidden_states,
            temb_img_silu=temb_img_silu,
            img_freqs=img_freqs,
            img_positions=img_positions,
            modulate_index=modulate_index,
        )

        txt_query, txt_key, txt_value, _, txt_gate1, txt_mod2 = self.infer_txt_qkv(
            txt_attn_phase=txt_attn_phase,
            encoder_hidden_states=encoder_hidden_states,
            temb_txt_silu=temb_txt_silu,
            txt_freqs=txt_freqs,
            txt_positions=txt_positions,
        )

        return (
            img_query,
            img_key,
            img_value,
            txt_query,
            txt_key,
            txt_value,
            img_gate1,
            txt_gate1,
            img_mod2,
            txt_mod2,
        )

    def infer_block_post_attn(
        self,
        ffn_phase,
        hidden_states,
        encoder_hidden_states,
        img_mod2,
        txt_mod2,
        modulate_index=None,
    ):
        """Norm2 + modulate + FFN after cross-attention."""
        return self.infer_ffn(
            ffn_phase=ffn_phase,
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            img_mod2=img_mod2,
            txt_mod2=txt_mod2,
            modulate_index=modulate_index,
        )

    def infer_block(
        self,
        block,
        hidden_states,
        encoder_hidden_states,
        temb_img_silu,
        temb_txt_silu,
        image_rotary_emb,
        image_rotary_positions,
        modulate_index=None,
    ):
        if self.use_magi_compile:
            (
                img_query,
                img_key,
                img_value,
                txt_query,
                txt_key,
                txt_value,
                img_gate1,
                txt_gate1,
                img_mod2,
                txt_mod2,
            ) = self.infer_block_pre_attn_magi(
                img_attn_phase=block.compute_phases[0],
                txt_attn_phase=block.compute_phases[1],
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                temb_img_silu=temb_img_silu,
                temb_txt_silu=temb_txt_silu,
                img_freqs=image_rotary_emb[0],
                txt_freqs=image_rotary_emb[1],
                img_positions=image_rotary_positions[0],
                txt_positions=image_rotary_positions[1],
                modulate_index=modulate_index,
            )
            hidden_states, encoder_hidden_states = self.infer_cross_attn(
                cross_attn_phase=block.compute_phases[2],
                seq_txt=encoder_hidden_states.shape[0],
                img_query=img_query,
                img_key=img_key,
                img_value=img_value,
                txt_query=txt_query,
                txt_key=txt_key,
                txt_value=txt_value,
                img_gate1=img_gate1,
                txt_gate1=txt_gate1,
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
            )
            return self.infer_block_post_attn_magi(
                ffn_phase=block.compute_phases[3],
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                img_mod2=img_mod2,
                txt_mod2=txt_mod2,
                modulate_index=modulate_index,
            )

        img_query, img_key, img_value, img_gate1, img_mod2 = self.infer_img_qkv(
            img_attn_phase=block.compute_phases[0],
            hidden_states=hidden_states,
            temb_img_silu=temb_img_silu,
            img_freqs=image_rotary_emb[0],
            img_positions=image_rotary_positions[0],
            modulate_index=modulate_index,
        )

        txt_query, txt_key, txt_value, seq_txt, txt_gate1, txt_mod2 = self.infer_txt_qkv(
            txt_attn_phase=block.compute_phases[1],
            encoder_hidden_states=encoder_hidden_states,
            temb_txt_silu=temb_txt_silu,
            txt_freqs=image_rotary_emb[1],
            txt_positions=image_rotary_positions[1],
        )

        hidden_states, encoder_hidden_states = self.infer_cross_attn(
            cross_attn_phase=block.compute_phases[2],
            seq_txt=seq_txt,
            img_query=img_query,
            img_key=img_key,
            img_value=img_value,
            txt_query=txt_query,
            txt_key=txt_key,
            txt_value=txt_value,
            img_gate1=img_gate1,
            txt_gate1=txt_gate1,
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
        )

        encoder_hidden_states, hidden_states = self.infer_ffn(
            ffn_phase=block.compute_phases[3],
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            img_mod2=img_mod2,
            txt_mod2=txt_mod2,
            modulate_index=modulate_index,
        )

        return encoder_hidden_states, hidden_states

    def infer_calculating(
        self,
        blocks,
        hidden_states,
        encoder_hidden_states,
        temb_img_silu,
        temb_txt_silu,
        image_rotary_emb,
        image_rotary_positions,
        modulate_index,
    ):
        trace_path = os.environ.get("QWEN_MAGI_PROFILE_TRACE")
        if trace_path:
            return self._infer_calculating_profiled(
                blocks,
                hidden_states,
                encoder_hidden_states,
                temb_img_silu,
                temb_txt_silu,
                image_rotary_emb,
                image_rotary_positions,
                modulate_index,
                trace_path,
            )

        for block_idx, block in enumerate(blocks):
            encoder_hidden_states, hidden_states = self.run_block(
                block_idx,
                block,
                hidden_states,
                encoder_hidden_states,
                temb_img_silu,
                temb_txt_silu,
                image_rotary_emb,
                image_rotary_positions,
                modulate_index,
            )
        return hidden_states

    if magi_compile is not None:

        def _magi_config_patch(c):
            return c.model_copy(
                update={
                    "enable_inductor_max_autotune": False,
                    "disable_cache": True,
                }
            )

        @magi_compile(
            dynamic_arg_dims={
                "hidden_states": 0,
                "encoder_hidden_states": 0,
                "img_freqs": 0,
                "txt_freqs": 0,
                "img_positions": 0,
                "txt_positions": 0,
                "modulate_index": 1,
            },
            config_patch=_magi_config_patch,
        )
        def infer_block_pre_attn_magi(
            self,
            img_attn_phase,
            txt_attn_phase,
            hidden_states,
            encoder_hidden_states,
            temb_img_silu,
            temb_txt_silu,
            img_freqs,
            txt_freqs,
            img_positions,
            txt_positions,
            modulate_index=None,
        ):
            return self.infer_block_pre_attn(
                img_attn_phase,
                txt_attn_phase,
                hidden_states,
                encoder_hidden_states,
                temb_img_silu,
                temb_txt_silu,
                img_freqs,
                txt_freqs,
                img_positions,
                txt_positions,
                modulate_index,
            )

        @magi_compile(
            dynamic_arg_dims={
                "hidden_states": 0,
                "encoder_hidden_states": 0,
                "modulate_index": 1,
            },
            config_patch=_magi_config_patch,
        )
        def infer_block_post_attn_magi(
            self,
            ffn_phase,
            hidden_states,
            encoder_hidden_states,
            img_mod2,
            txt_mod2,
            modulate_index=None,
        ):
            return self.infer_block_post_attn(
                ffn_phase,
                hidden_states,
                encoder_hidden_states,
                img_mod2,
                txt_mod2,
                modulate_index,
            )

    def infer(self, block_weights, pre_infer_out):
        self.reset_infer_states(block_weights.blocks, pre_infer_out, self.scheduler.infer_condition)
        return self.infer_func(
            block_weights.blocks,
            pre_infer_out.hidden_states,
            pre_infer_out.encoder_hidden_states,
            pre_infer_out.temb_img_silu,
            pre_infer_out.temb_txt_silu,
            pre_infer_out.image_rotary_emb,
            pre_infer_out.image_rotary_positions,
            self.scheduler.modulate_index,
        )
