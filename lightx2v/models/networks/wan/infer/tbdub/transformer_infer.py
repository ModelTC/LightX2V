import torch
import torch.nn.functional as F

from lightx2v.models.networks.wan.infer.offload.transformer_infer import WanOffloadTransformerInfer


class TBDubTransformerInfer(WanOffloadTransformerInfer):
    def __init__(self, config):
        super().__init__(config)
        # The reference/target RoPE layout is not one contiguous video grid.
        self._sol_global_morton_enabled = False

    def infer_audio_cross_attn(self, phase, target, audio):
        frames, audio_tokens, _ = audio.shape
        spatial_tokens = target.shape[0] // frames
        q = phase.audio_norm_q.apply(phase.audio_q.apply(phase.norm4.apply(target))).reshape(frames, spatial_tokens, self.num_heads, self.head_dim)
        context = audio.reshape(-1, audio.shape[-1])
        kv = getattr(phase, "audio_kv", None)
        k, v = kv.apply(context) if kv is not None else (phase.audio_k.apply(context), phase.audio_v.apply(context))
        k = phase.audio_norm_k.apply(k).reshape(frames, audio_tokens, self.num_heads, self.head_dim)
        v = v.reshape(frames, audio_tokens, self.num_heads, self.head_dim)
        output = phase.audio_attn.apply(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=torch.arange(frames + 1, device=q.device, dtype=torch.int32) * spatial_tokens,
            cu_seqlens_kv=torch.arange(frames + 1, device=q.device, dtype=torch.int32) * audio_tokens,
            max_seqlen_q=spatial_tokens,
            max_seqlen_kv=audio_tokens,
        )
        return phase.audio_o.apply(output.reshape(-1, self.num_heads * self.head_dim))

    def condition_local_target(self, phase, x, pre_infer_out):
        args = pre_infer_out.adapter_args
        target_tokens = args["target_tokens"]
        start = args.get("token_start", 0)
        reference_len = max(0, target_tokens - start)
        if reference_len >= x.shape[0]:
            return x

        target = x[reference_len:]
        self.cross_attn_cu_seqlens_q = torch.tensor([0, target.shape[0]], dtype=torch.int32)
        target, text_output = self.infer_cross_attn(phase, target, pre_infer_out.context, None, None)
        target = target + text_output
        audio = args["audio_embedding"]
        spatial_tokens = target_tokens // audio.shape[0]
        first_frame, left = divmod(max(0, start - target_tokens), spatial_tokens)
        right = (-(left + target.shape[0])) % spatial_tokens
        # Audio KV is frame-local. Pad only query rows at a split frame boundary.
        queries = F.pad(target, (0, 0, left, right)) if left or right else target
        frames = queries.shape[0] // spatial_tokens
        audio_out = self.infer_audio_cross_attn(phase, queries, audio[first_frame : first_frame + frames])
        target = target + audio_out[left : left + target.shape[0]]
        return torch.cat((x[:reference_len], target)) if reference_len else target

    def infer_block(self, block, x, pre_infer_out, self_attn_kwargs=None):
        self_phase, cross_phase, ffn_phase = block.compute_phases
        shift, scale, gate, ffn_shift, ffn_scale, ffn_gate = self.pre_process(self_phase.modulation, pre_infer_out.embed0)
        y = self.infer_self_attn(self_phase, x, shift, scale, **(self_attn_kwargs or {}))
        x = self.post_process(x, y, gate, pre_infer_out)
        x = self.condition_local_target(cross_phase, x, pre_infer_out)
        y = self.infer_ffn(ffn_phase, x, None, ffn_shift, ffn_scale, ffn_gate)
        return self.post_process(x, y, ffn_gate, pre_infer_out)
