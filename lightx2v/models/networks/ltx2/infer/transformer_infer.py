"""
Transformer inference module for LTX2 transformer model.

This module handles transformer block inference including:
- Self-attention
- Cross-attention
- Feed-forward network
- Audio-video cross-attention (if applicable)
"""

from __future__ import annotations

import torch
import torch.distributed as dist

from lightx2v.common.transformer_infer.transformer_infer import BaseTransformerInfer
from lightx2v.models.networks.ltx2.infer.module_io import LTX2PreInferModuleOutput
from lightx2v.models.networks.ltx2.infer.triton_ops import fuse_scale_shift_kernel
from lightx2v.models.networks.ltx2.infer.utils import modulate_torch_naive
from lightx2v_platform.ops.norm import get_ltx2_rmsnorm_modulate_backend


class LTX2TransformerInfer(BaseTransformerInfer):
    """
    Transformer inference module for LTX2 transformer.

    Handles all transformer block inference.
    """

    def __init__(self, config):
        """
        Initialize transformer inference module.

        Args:
            config: Model configuration dictionary
        """
        self.config = config
        self.blocks_num = config.get("num_layers", 48)
        self.v_num_heads = config.get("num_attention_heads", 32)
        self.v_head_dim = config.get("attention_head_dim", 128)
        self.a_num_heads = config.get("audio_num_attention_heads", 32)
        self.a_head_dim = config.get("audio_attention_head_dim", 64)
        self.clean_cuda_cache = config.get("clean_cuda_cache", False)
        self.cross_attention_adaln = config.get("cross_attention_adaln", False)
        self.apply_gated_attention = config.get("apply_gated_attention", False)
        self.seq_parallel = config.get("seq_parallel", False)

        if self.seq_parallel:
            self.seq_p_group = config.get("device_mesh").get_group(mesh_dim="seq_p")
            parallel_config = config.get("parallel", {})
            self.seq_p_prepost_backend = parallel_config.get("seq_p_prepost_backend", "torch")
            self.seq_p_a2a_backend = parallel_config.get("seq_p_a2a_backend", "torch")
            self.seq_p_quant_scheme = parallel_config.get("seq_p_quant_scheme")
            if self.seq_p_quant_scheme is not None and self.seq_p_quant_scheme not in ("fp8", "fp4"):
                raise ValueError(f"Unknown seq_p_quant_scheme={self.seq_p_quant_scheme!r}; expected None, 'fp8', or 'fp4'.")
        else:
            self.seq_p_group = None
            self.seq_p_prepost_backend = "torch"
            self.seq_p_a2a_backend = "torch"
            self.seq_p_quant_scheme = None

        # Initialize tensor parallel group
        if config.get("tensor_parallel", False):
            self.tp_group = config.get("device_mesh").get_group(mesh_dim="tensor_p")
            self.tp_rank = dist.get_rank(self.tp_group)
            self.tp_size = dist.get_world_size(self.tp_group)
        else:
            self.tp_group = None
            self.tp_rank = 0
            self.tp_size = 1

        modulate_type = config.get("modulate_type", "triton")
        if modulate_type == "triton":
            self.modulate_func = fuse_scale_shift_kernel
        elif modulate_type == "torch":
            self.modulate_func = modulate_torch_naive
        else:
            raise ValueError(f"Unsupported modulate_type={modulate_type!r}; expected 'torch' or 'triton'.")
        self.init_compile(config)
        self.reset_infer_states()
        self.reset_guidance_perturbation()

    def _apply_rope(self, rope, tensor, freqs):
        cos, _ = freqs
        if tensor.ndim != 4 and cos.ndim == 4:
            batch, heads, tokens, _ = cos.shape
            tensor = tensor.reshape(batch, tokens, heads, -1).swapaxes(1, 2)
            output = rope.apply_single(tensor, freqs)
            return output.swapaxes(1, 2).reshape(batch, tokens, -1)
        return rope.apply_single(tensor, freqs)

    def set_scheduler(self, scheduler):
        """Set the scheduler for inference."""
        self.scheduler = scheduler

    def reset_infer_states(self):
        """Reset inference states for cumulative sequence lengths."""
        # Only cache cu_seqlens_qkv for self-attention (q, k, v have same length)
        # For cross-attention, cu_seqlens_kv varies by context type, create dynamically
        self.v_attn_cu_seqlens_qkv = None  # For video self-attention
        self.a_attn_cu_seqlens_qkv = None  # For audio self-attention

    def reset_guidance_perturbation(self) -> None:
        """Clear STG / isolated-modality flags (ltx_core PerturbationType parity)."""
        self._mm_skip_video_self_blocks = frozenset()
        self._mm_skip_audio_self_blocks = frozenset()
        self._mm_skip_a2v = False
        self._mm_skip_v2a = False

    def set_guidance_perturbation(
        self,
        *,
        skip_video_self_blocks: frozenset | set | tuple | list | None = None,
        skip_audio_self_blocks: frozenset | set | tuple | list | None = None,
        skip_a2v: bool = False,
        skip_v2a: bool = False,
    ) -> None:
        """
        Per-forward perturbation for mm_guider:
        - STG: skip full self-attention on listed block indices (value-only path, ltx SKIP_*_SELF_ATTN).
        - Isolated modality: skip audio↔video cross-attn on all blocks (ltx SKIP_A2V / SKIP_V2A, blocks=None).
        """
        self._mm_skip_video_self_blocks = frozenset(skip_video_self_blocks or ())
        self._mm_skip_audio_self_blocks = frozenset(skip_audio_self_blocks or ())
        self._mm_skip_a2v = bool(skip_a2v)
        self._mm_skip_v2a = bool(skip_v2a)

    def _create_cu_seqlens(self, seq_len: int) -> torch.Tensor:
        """
        Create cumulative sequence lengths tensor for attention.

        Args:
            seq_len: Sequence length

        Returns:
            Cumulative sequence lengths tensor [0, seq_len]
        """
        return torch.tensor([0, seq_len]).cumsum(0, dtype=torch.int32)

    def _gather_cross_attn_context(self, context: torch.Tensor, k_pe=None):
        """
        Gather context and k_pe from all ranks for cross-attention in sequence parallel mode.

        Args:
            context: Local context tensor to gather
            k_pe: Optional tuple of (cos_freqs, sin_freqs) for key positional embeddings

        Returns:
            Tuple of (gathered_context, gathered_k_pe)
        """
        world_size = dist.get_world_size(self.seq_p_group)

        # Gather context
        context_gathered = [torch.zeros_like(context) for _ in range(world_size)]
        dist.all_gather(context_gathered, context, group=self.seq_p_group)
        gathered_context = torch.cat(context_gathered, dim=0)

        # Gather k_pe if provided
        gathered_k_pe = k_pe
        if k_pe is not None:
            cos_freqs, sin_freqs = k_pe
            # Determine sequence dimension: for 4D tensors [B, H, T, D], seq_dim is 2
            seq_dim = 2 if cos_freqs.dim() == 4 else (0 if cos_freqs.dim() == 2 else 1)

            cos_gathered = [torch.zeros_like(cos_freqs) for _ in range(world_size)]
            sin_gathered = [torch.zeros_like(sin_freqs) for _ in range(world_size)]
            dist.all_gather(cos_gathered, cos_freqs.contiguous(), group=self.seq_p_group)
            dist.all_gather(sin_gathered, sin_freqs.contiguous(), group=self.seq_p_group)
            gathered_k_pe = (torch.cat(cos_gathered, dim=seq_dim), torch.cat(sin_gathered, dim=seq_dim))

        return gathered_context, gathered_k_pe

    def _norm_and_modulate(
        self,
        norm,
        x: torch.Tensor,
        scale: torch.Tensor,
        shift: torch.Tensor,
    ) -> torch.Tensor:
        backend = get_ltx2_rmsnorm_modulate_backend()
        if backend is not None:
            fused = backend.try_fused_rmsnorm_modulate_with_norm(norm, x, scale, shift)
            if fused is not None:
                return fused
        return self.modulate_func(norm.apply(x), scale, shift)

    def _apply_text_cross_attention_adaln(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        attn_phase,
        scale_shift_table: torch.Tensor,
        timesteps: torch.Tensor,
        prompt_scale_shift_table: torch.Tensor,
        prompt_timestep: torch.Tensor,
        is_audio: bool,
        norm,
    ) -> torch.Tensor:
        """Text cross-attention with per-block prompt AdaLN (ltx_core apply_cross_attention_adaln)."""
        q_shift, q_scale, q_gate = self._get_ada_values(scale_shift_table, timesteps, slice(6, 9))
        backend = get_ltx2_rmsnorm_modulate_backend()
        attn_input = backend.try_fused_rmsnorm_modulate_with_norm(norm, x, q_scale, q_shift) if backend is not None else None
        if attn_input is None:
            norm_x = norm.apply(x.unsqueeze(0)).squeeze(0)
            attn_input = norm_x * (1 + q_scale) + q_shift

        d = prompt_scale_shift_table.shape[-1]
        pt = prompt_timestep.to(device=x.device, dtype=x.dtype)
        tbl = prompt_scale_shift_table.to(device=x.device, dtype=x.dtype)
        # ltx: prompt_scale_shift_table[None, None] + prompt_timestep.reshape(batch_size, prompt_timestep.shape[1], 2, -1)
        tbl_4d = tbl.view(1, 1, 2, d)
        if x.dim() == 3:
            batch_size = x.shape[0]
            if pt.dim() == 1:
                pt = pt.unsqueeze(0)
            pt_4d = pt.reshape(batch_size, pt.shape[1], 2, d)
        else:
            # x is [T, C] (no explicit batch): same as ltx B=1, prompt [1, T', 2*d] with T' usually 1
            if pt.dim() == 1:
                pt = pt.unsqueeze(0)
            pt_4d = pt.reshape(1, -1, 2, d)
        shift_kv, scale_kv = (tbl_4d + pt_4d).unbind(dim=2)
        # Keep (1, T', d) for broadcast like ltx; do not squeeze to 1d (avoids subtle broadcast/order issues)

        encoder_hidden = context * (1 + scale_kv) + shift_kv

        attn_out = self._infer_attn(
            attn_phase,
            attn_input.squeeze(0),
            context=encoder_hidden.squeeze(0),
            pe=None,
            k_pe=None,
            is_audio=is_audio,
            need_gather_video_context=False,
            norm=norm,
        )
        return attn_out * q_gate

    def _infer_attn(
        self,
        attn_phase,
        x: torch.Tensor,
        context=None,
        pe=None,
        k_pe=None,
        is_audio=False,
        need_gather_video_context=False,  # Only True for video-to-audio cross-attention
        bypass_attention: bool = False,
        norm=None,
    ) -> torch.Tensor:
        """
        Unified attention inference method supporting both TP and non-TP modes.

        Args:
            attn_phase: LTX2Attention or LTX2AttentionTP instance
            x: Input tensor [seq_len, hidden_dim]
            context: Context tensor for cross-attention (None for self-attention)
            pe: Positional embeddings for query
            k_pe: Positional embeddings for key
            is_audio: Whether this is audio attention
            need_gather_video_context: Whether to gather video context for cross-attention (only for SP)
            bypass_attention: Self-attn only — skip Q/K/attn, use value projection path (ltx all_perturbed).

        Returns:
            Attention output tensor [seq_len, hidden_dim]
        """
        use_tp = self.tp_size > 1
        is_self_attn = context is None
        context = x if is_self_attn else context
        if is_self_attn or self.apply_gated_attention:
            q_in = x
        else:
            if norm is None:
                raise ValueError("A registered RMSNorm module is required for cross-attention.")
            q_in = norm.apply(x)

        num_heads = self.v_num_heads if not is_audio else self.a_num_heads
        head_dim = self.v_head_dim if not is_audio else self.a_head_dim
        num_heads_effective = num_heads // self.tp_size if use_tp else num_heads

        if bypass_attention:
            if not is_self_attn:
                raise ValueError("bypass_attention is only valid for self-attention (STG).")
            v = attn_phase.to_v.apply(context)
            v = v.view(-1, num_heads_effective, head_dim)
            seq_len_bypass = v.size(0)
            out = v
            if self.apply_gated_attention:
                gate_logits = attn_phase.to_gate_logits.apply(q_in)
                gates = 2.0 * torch.sigmoid(gate_logits)
                out = out * gates.unsqueeze(-1)
            out = out.reshape(seq_len_bypass, num_heads_effective * head_dim)
            return attn_phase.to_out.apply(out)

        q = attn_phase.to_q.apply(q_in)
        # For sequence parallel (non-TP), gather context if needed
        if need_gather_video_context and self.seq_parallel and not use_tp:
            context, k_pe = self._gather_cross_attn_context(context, k_pe)
        k = attn_phase.to_k.apply(context)
        v = attn_phase.to_v.apply(context)
        q = attn_phase.q_norm.apply(q)
        k = attn_phase.k_norm.apply(k)
        if pe is not None:
            q = self._apply_rope(attn_phase.rope, q, pe)
            k = self._apply_rope(attn_phase.rope, k, pe if k_pe is None else k_pe)

        q = q.view(-1, num_heads_effective, head_dim)
        k = k.view(-1, num_heads_effective, head_dim)
        v = v.view(-1, num_heads_effective, head_dim)

        seq_len = q.size(0)
        # For video self-attention with sequence parallel (non-TP only)
        if is_self_attn and not is_audio and self.seq_parallel and not use_tp:
            out, aux_out = attn_phase.attn_func_parallel.apply(
                q=q,
                k=k,
                v=v,
                attention_module=attn_phase.attn_func,
                seq_p_group=self.seq_p_group,
                prepost_backend=self.seq_p_prepost_backend,
                a2a_backend=self.seq_p_a2a_backend,
                quant_scheme=self.seq_p_quant_scheme,
                tensor_fusion=False,
                head_parallel=False,
                attention_kwargs={},
            )
            if aux_out is not None:
                raise RuntimeError("LTX2 video self-attention received an unexpected auxiliary output.")
        else:
            # For all other attention types (cross-attn, audio self-attn, TP, non-parallel)
            # Cache cu_seqlens_qkv for self-attention only
            if is_self_attn:
                if not is_audio and self.v_attn_cu_seqlens_qkv is None:
                    self.v_attn_cu_seqlens_qkv = self._create_cu_seqlens(q.shape[0])
                elif is_audio and self.a_attn_cu_seqlens_qkv is None:
                    self.a_attn_cu_seqlens_qkv = self._create_cu_seqlens(q.shape[0])

                cu_seqlens_q = self.v_attn_cu_seqlens_qkv if not is_audio else self.a_attn_cu_seqlens_qkv
                cu_seqlens_kv = cu_seqlens_q
            else:
                # For cross-attention, always create cu_seqlens dynamically
                # because k length varies by context type (text, audio, video)
                cu_seqlens_q = self._create_cu_seqlens(q.shape[0])
                cu_seqlens_kv = self._create_cu_seqlens(k.shape[0])

            out = attn_phase.attn_func.apply(
                q=q,
                k=k,
                v=v,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_kv=cu_seqlens_kv,
                max_seqlen_q=q.size(0),
                max_seqlen_kv=k.size(0),
            )
        # Per-head gating (LTX2.3+ apply_gated_attention), matches ltx_core Attention.forward
        if self.apply_gated_attention:
            gate_logits = attn_phase.to_gate_logits.apply(q_in)
            gates = 2.0 * torch.sigmoid(gate_logits)
            out = out.view(seq_len, num_heads_effective, head_dim)
            out = out * gates.unsqueeze(-1)
            out = out.reshape(seq_len, num_heads_effective * head_dim)
        return attn_phase.to_out.apply(out)

    def _infer_ffn(self, ffn_phase, x: torch.Tensor) -> torch.Tensor:
        """
        Unified feed-forward network inference method supporting both TP and non-TP modes.

        Args:
            ffn_phase: LTX2FFN or LTX2FFNTP instance
            x: Input tensor [seq_len, hidden_dim]

        Returns:
            FFN output tensor [seq_len, hidden_dim]
        """
        x = ffn_phase.net_0_proj.apply(x)
        x = torch.nn.functional.gelu(x, approximate="tanh")
        return ffn_phase.net_2.apply(x)

    @torch.no_grad()
    def infer_block(
        self,
        block,
        vx,
        ax,
        pre_infer_out: LTX2PreInferModuleOutput,
        skip_video_self: bool,
        skip_audio_self: bool,
        skip_a2v: bool,
        skip_v2a: bool,
    ):
        """
        Perform inference for a single transformer block.

        Args:
            block: Single LTX2TransformerBlock instance
            vx: Video hidden states
            ax: Audio hidden states
            pre_infer_out: LTX2PreInferModuleOutput from pre-inference
            skip_video_self: Whether to skip video self-attention
            skip_audio_self: Whether to skip audio self-attention
            skip_a2v: Whether to skip audio-to-video cross-attention
            skip_v2a: Whether to skip video-to-audio cross-attention

        Returns:
            Tuple of (vx, ax) after processing this block
        """
        # Video self-attention and cross-attention
        vshift_msa, vscale_msa, vgate_msa = self._get_ada_values(
            block.scale_shift_table.tensor,
            pre_infer_out.video_args.timesteps,
            slice(0, 3),
        )

        norm_vx = self._norm_and_modulate(block.norm, vx, vscale_msa, vshift_msa)
        # Video self-attention
        vx = (
            vx
            + self._infer_attn(
                attn_phase=block.compute_phases[0],
                x=norm_vx,
                pe=pre_infer_out.video_args.positional_embeddings,
                is_audio=False,
                bypass_attention=skip_video_self,
                norm=block.norm,
            )
            * vgate_msa
        )
        # Video cross-attention
        if self.cross_attention_adaln:
            vx = vx + self._apply_text_cross_attention_adaln(
                vx,
                pre_infer_out.video_args.context,
                block.compute_phases[1],
                block.scale_shift_table.tensor,
                pre_infer_out.video_args.timesteps,
                block.prompt_scale_shift_table.tensor,
                pre_infer_out.video_args.prompt_timestep,
                is_audio=False,
                norm=block.norm,
            )
        else:
            vx = vx + self._infer_attn(
                attn_phase=block.compute_phases[1],
                x=block.norm.apply(vx),
                context=pre_infer_out.video_args.context,
                is_audio=False,
                norm=block.norm,
            )

        del vshift_msa, vscale_msa, vgate_msa

        # Audio self-attention and cross-attention
        ashift_msa, ascale_msa, agate_msa = self._get_ada_values(
            block.audio_scale_shift_table.tensor,
            pre_infer_out.audio_args.timesteps,
            slice(0, 3),
        )

        norm_ax = self._norm_and_modulate(block.norm, ax, ascale_msa, ashift_msa)

        # Audio self-attention
        ax = (
            ax
            + self._infer_attn(
                attn_phase=block.compute_phases[2],
                x=norm_ax,
                pe=pre_infer_out.audio_args.positional_embeddings,
                is_audio=True,
                bypass_attention=skip_audio_self,
                norm=block.norm,
            )
            * agate_msa
        )
        # Audio cross-attention
        if self.cross_attention_adaln:
            ax = ax + self._apply_text_cross_attention_adaln(
                ax,
                pre_infer_out.audio_args.context,
                block.compute_phases[3],
                block.audio_scale_shift_table.tensor,
                pre_infer_out.audio_args.timesteps,
                block.audio_prompt_scale_shift_table.tensor,
                pre_infer_out.audio_args.prompt_timestep,
                is_audio=True,
                norm=block.norm,
            )
        else:
            ax = ax + self._infer_attn(
                attn_phase=block.compute_phases[3],
                x=block.norm.apply(ax),
                context=pre_infer_out.audio_args.context,
                is_audio=True,
                norm=block.norm,
            )

        del ashift_msa, ascale_msa, agate_msa

        # Audio-video cross-attention
        vx_norm3 = block.norm.apply(vx)
        ax_norm3 = block.norm.apply(ax)

        # Get audio scale-shift values
        (
            scale_ca_audio_hidden_states_a2v,
            shift_ca_audio_hidden_states_a2v,
            scale_ca_audio_hidden_states_v2a,
            shift_ca_audio_hidden_states_v2a,
            gate_out_v2a,
        ) = self._get_av_ca_ada_values(
            block.scale_shift_table_a2v_ca_audio.tensor,
            pre_infer_out.audio_args.cross_scale_shift_timestep,
            pre_infer_out.audio_args.cross_gate_timestep,
        )

        # Get video scale-shift values
        (
            scale_ca_video_hidden_states_a2v,
            shift_ca_video_hidden_states_a2v,
            scale_ca_video_hidden_states_v2a,
            shift_ca_video_hidden_states_v2a,
            gate_out_a2v,
        ) = self._get_av_ca_ada_values(
            block.scale_shift_table_a2v_ca_video.tensor,
            pre_infer_out.video_args.cross_scale_shift_timestep,
            pre_infer_out.video_args.cross_gate_timestep,
        )

        # Audio-to-video cross-attention
        # Video queries attend to audio context
        # Audio is global (not split), so no need to gather
        vx_scaled = self.modulate_func(vx_norm3, scale_ca_video_hidden_states_a2v, shift_ca_video_hidden_states_a2v)
        ax_scaled = self.modulate_func(ax_norm3, scale_ca_audio_hidden_states_a2v, shift_ca_audio_hidden_states_a2v)

        # Audio-to-video cross-attention (ltx: skip when SKIP_A2V_CROSS_ATTN for this block / all blocks)
        if not skip_a2v:
            vx = (
                vx
                + self._infer_attn(
                    attn_phase=block.compute_phases[4],
                    x=vx_scaled,
                    context=ax_scaled,
                    pe=pre_infer_out.video_args.cross_positional_embeddings,
                    k_pe=pre_infer_out.audio_args.cross_positional_embeddings,
                    is_audio=True,
                    need_gather_video_context=False,  # Audio is global, no gather needed
                    norm=block.norm,
                )
                * gate_out_a2v
            )

        # Video-to-audio cross-attention
        # Audio queries need to attend to full video context
        # In TP, video is NOT split (unlike SP), so no gather needed
        ax_scaled = self.modulate_func(ax_norm3, scale_ca_audio_hidden_states_v2a, shift_ca_audio_hidden_states_v2a)
        vx_scaled = self.modulate_func(vx_norm3, scale_ca_video_hidden_states_v2a, shift_ca_video_hidden_states_v2a)

        if not skip_v2a:
            ax = (
                ax
                + self._infer_attn(
                    attn_phase=block.compute_phases[5],
                    x=ax_scaled,
                    context=vx_scaled,
                    pe=pre_infer_out.audio_args.cross_positional_embeddings,
                    k_pe=pre_infer_out.video_args.cross_positional_embeddings,
                    is_audio=True,
                    need_gather_video_context=not (self.tp_size > 1),  # Need gather for SP, not for TP
                    norm=block.norm,
                )
                * gate_out_v2a
            )

        del gate_out_a2v, gate_out_v2a
        del (
            scale_ca_video_hidden_states_a2v,
            shift_ca_video_hidden_states_a2v,
            scale_ca_audio_hidden_states_a2v,
            shift_ca_audio_hidden_states_a2v,
            scale_ca_video_hidden_states_v2a,
            shift_ca_video_hidden_states_v2a,
            scale_ca_audio_hidden_states_v2a,
            shift_ca_audio_hidden_states_v2a,
        )

        # Video feed-forward
        vshift_mlp, vscale_mlp, vgate_mlp = self._get_ada_values(
            block.scale_shift_table.tensor,
            pre_infer_out.video_args.timesteps,
            slice(3, 6),
        )
        vx_scaled = self._norm_and_modulate(block.norm, vx, vscale_mlp, vshift_mlp)
        vx = vx + self._infer_ffn(block.compute_phases[6], vx_scaled) * vgate_mlp
        del vshift_mlp, vscale_mlp, vgate_mlp

        # Audio feed-forward
        ashift_mlp, ascale_mlp, agate_mlp = self._get_ada_values(
            block.audio_scale_shift_table.tensor,
            pre_infer_out.audio_args.timesteps,
            slice(3, 6),
        )
        ax_scaled = self._norm_and_modulate(block.norm, ax, ascale_mlp, ashift_mlp)
        ax = ax + self._infer_ffn(block.compute_phases[7], ax_scaled) * agate_mlp
        del ashift_mlp, ascale_mlp, agate_mlp

        if self.clean_cuda_cache:
            torch.cuda.empty_cache()

        return vx, ax

    def infer(self, weights, pre_infer_out: LTX2PreInferModuleOutput):
        """
        Perform transformer blocks inference.

        Args:
            weights: LTX2TransformerWeights instance
            pre_infer_out: LTX2PreInferModuleOutput from pre-inference

        Returns:
            Tuple of (video_x, audio_x, video_timestep, audio_timestep) after transformer blocks
        """
        # Reset inference states at the beginning of each inference
        self.reset_infer_states()

        vx = pre_infer_out.video_args.x
        ax = pre_infer_out.audio_args.x
        if self.use_compile:
            self.v_attn_cu_seqlens_qkv = self._create_cu_seqlens(vx.shape[0])
            self.a_attn_cu_seqlens_qkv = self._create_cu_seqlens(ax.shape[0])

        # Process all transformer blocks
        for block_idx in range(self.blocks_num):
            block = weights.blocks[block_idx]
            vx, ax = self.run_block(
                block_idx,
                block,
                vx,
                ax,
                pre_infer_out,
                block_idx in self._mm_skip_video_self_blocks,
                block_idx in self._mm_skip_audio_self_blocks,
                self._mm_skip_a2v,
                self._mm_skip_v2a,
            )
        return vx, ax, pre_infer_out.video_args.embedded_timestep, pre_infer_out.audio_args.embedded_timestep

    def _get_ada_values(
        self,
        scale_shift_table: torch.Tensor,
        timestep: torch.Tensor,
        indices: slice,
    ) -> tuple[torch.Tensor, ...]:
        """Get adaptive values from scale-shift table (no batch dimension)."""
        # timestep shape: [seq_len, total_dim] where total_dim = num_ada_params * hidden_dim
        # scale_shift_table shape: [num_ada_params, hidden_dim]
        num_ada_params = scale_shift_table.shape[0]

        # Reshape timestep to [seq_len, num_ada_params, hidden_dim]
        timestep_reshaped = timestep.reshape(timestep.shape[0], num_ada_params, -1)

        ada_values = (scale_shift_table[indices].unsqueeze(0).to(device=timestep.device, dtype=timestep.dtype) + timestep_reshaped[:, indices, :]).unbind(dim=1)
        return ada_values

    def _get_av_ca_ada_values(
        self,
        scale_shift_table: torch.Tensor,
        scale_shift_timestep: torch.Tensor,
        gate_timestep: torch.Tensor,
        num_scale_shift_values: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get AV cross-attention Ada values (no batch dimension)."""
        # scale_shift_timestep shape: [seq_len, total_dim]
        # gate_timestep shape: [seq_len, total_dim]
        # scale_shift_table shape: [5, hidden_dim] (4 for scale/shift + 1 for gate)

        # Process scale-shift values (4 parameters)
        num_ss_params = num_scale_shift_values  # Should be 4
        ss_table = scale_shift_table[:num_ss_params, :]  # [4, hidden_dim]
        ss_reshaped = scale_shift_timestep.reshape(scale_shift_timestep.shape[0], num_ss_params, -1)  # [seq_len, 4, hidden_dim]
        scale_shift_ada_values = (ss_table.unsqueeze(0).to(device=scale_shift_timestep.device, dtype=scale_shift_timestep.dtype) + ss_reshaped).unbind(
            dim=1
        )  # Returns 4 tensors of shape [seq_len, hidden_dim]

        # Process gate values (1 parameter)
        gate_table = scale_shift_table[num_ss_params:, :]  # [1, hidden_dim]
        gate_reshaped = gate_timestep.reshape(gate_timestep.shape[0], gate_table.shape[0], -1)  # [seq_len, 1, hidden_dim]
        gate_values = (gate_table.unsqueeze(0).to(device=gate_timestep.device, dtype=gate_timestep.dtype) + gate_reshaped).unbind(dim=1)  # Returns 1 tensor of shape [seq_len, hidden_dim]

        return (*scale_shift_ada_values, *gate_values)
