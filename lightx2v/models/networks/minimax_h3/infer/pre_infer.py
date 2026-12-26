import math

import torch
import torch.distributed as dist
import torch.nn.functional as F

from lightx2v.models.networks.minimax_h3.infer.module_io import MiniMaxH3PreInferOutput
from lightx2v.models.networks.minimax_h3.parallel import packed_row_slice
from lightx2v.utils.envs import GET_DTYPE
from lightx2v.utils.registry_factory import ATTN_WEIGHT_REGISTER


def timestep_embedding(timesteps: torch.Tensor, embedding_dim: int = 256) -> torch.Tensor:
    """Diffusers Timesteps(..., flip_sin_to_cos=True, shift=0), reproduced locally."""
    if timesteps.ndim != 1:
        raise ValueError(f"timesteps must be one-dimensional, got {tuple(timesteps.shape)}")
    half_dim = embedding_dim // 2
    exponent = -math.log(10000) * torch.arange(0, half_dim, dtype=torch.float32, device=timesteps.device)
    exponent = exponent / half_dim
    phases = timesteps[:, None].float() * torch.exp(exponent)[None]
    embedding = torch.cat((torch.cos(phases), torch.sin(phases)), dim=-1)
    if embedding_dim % 2:
        embedding = F.pad(embedding, (0, 1))
    return embedding


class MiniMaxH3PreInfer:
    def __init__(self, config):
        self.config = config
        global_num_heads = int(config.get("num_attention_heads", 56))
        if config.get("tensor_parallel", False) and config.get("text_refiner_tensor_parallel", True):
            tp_group = config["device_mesh"].get_group(mesh_dim="tensor_p")
            tp_size = dist.get_world_size(tp_group)
        else:
            tp_size = 1
        self.num_heads = global_num_heads // tp_size
        self.head_dim = int(config.get("attention_head_dim", 128))
        self.hidden_size = int(config.get("hidden_size", 5376))
        self.rope_freq_dim = int(config.get("rope_freq_dim", 16))
        self.rope_theta = float(config.get("rope_theta", 10000.0))
        self.inv_freq = None
        self.freq_dim = int(config.get("freq_dim", 256))
        self.use_adaln_cache = bool(config.get("use_adaln_cache", False))
        self._cu_seqlens_cache = {}

    def set_scheduler(self, scheduler):
        self.scheduler = scheduler

    def _cu_seqlens(self, hidden_states, backend_key):
        attn_type = self.config.get(backend_key, self.config.get("attn_type", "flash_attn3"))
        if attn_type in ("flash_attn3", "sage_attn2", "torch_sdpa"):
            return None
        backend = ATTN_WEIGHT_REGISTER[attn_type]
        device = hidden_states.device if getattr(backend, "cu_seqlens_on_device", True) else torch.device("cpu")
        length = hidden_states.shape[0]
        # Keep only the latest shape for each of the text and DiT sequences.
        cached = self._cu_seqlens_cache.get(backend_key)
        if cached is None or cached[0] != length or cached[1].device != device:
            cached = (length, torch.tensor((0, length), dtype=torch.int32, device=device))
            self._cu_seqlens_cache[backend_key] = cached
        return cached[1]

    def _attention(self, weights, hidden_states, cu_seqlens):
        q = weights.to_q.apply(hidden_states).unflatten(-1, (self.num_heads, self.head_dim))
        k = weights.to_k.apply(hidden_states).unflatten(-1, (self.num_heads, self.head_dim))
        v = weights.to_v.apply(hidden_states).unflatten(-1, (self.num_heads, self.head_dim))
        q = weights.norm_q.apply(q)
        k = weights.norm_k.apply(k)
        seq_len = q.shape[0]
        out = weights.calculate.apply(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            max_seqlen_q=seq_len,
            max_seqlen_kv=seq_len,
            causal=False,
        )
        return weights.to_out.apply(out.to(GET_DTYPE()))

    @staticmethod
    def _ff(weights, hidden_states):
        value, gate = weights.in_proj.apply(hidden_states).chunk(2, dim=-1)
        return weights.out_proj.apply(value * F.silu(gate))

    def _refine_text(self, weights, text_embeds):
        cu_seqlens = self._cu_seqlens(text_embeds, "refiner_attn_type")
        for block in weights.refiner_blocks:
            text_embeds = text_embeds + self._attention(block.attn, block.norm1.apply(text_embeds), cu_seqlens)
            text_embeds = text_embeds + self._ff(block.ff, block.norm2.apply(text_embeds))
        return weights.refiner_final_norm.apply(text_embeds)

    @torch.inference_mode(False)
    def _rotary_embedding(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        position_ids = position_ids.to(torch.float32)
        if self.inv_freq is None or self.inv_freq.device != position_ids.device:
            exponent = torch.arange(0, 2 * self.rope_freq_dim, 2, dtype=torch.float32, device=position_ids.device) / (2 * self.rope_freq_dim)
            self.inv_freq = 1.0 / (self.rope_theta**exponent)
        freqs = position_ids.unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        freqs_t, freqs_h, freqs_w = freqs.unbind(dim=1)
        freqs = torch.cat((freqs_t, freqs_h, freqs_w), dim=-1)
        freqs = torch.cat((freqs, freqs), dim=-1)
        return freqs.cos(), freqs.sin()

    def project_audio(self, weights):
        return weights.audio_proj_in.apply(self.scheduler.audio_latents.float()).to(GET_DTYPE())

    def prepare_rope(self):
        return self._rotary_embedding(self.scheduler.layout.position_ids)

    def prepare_text(self, weights, prompt_embeds):
        projected = weights.context_embedder.apply(prompt_embeds.to(GET_DTYPE()))
        return self._refine_text(weights, projected)

    def prepare_inputs(self, weights, prompt_embeds):
        layout = self.scheduler.layout
        bulk_dtype = GET_DTYPE()

        video_embeds = weights.proj_in.apply(self.scheduler.video_latents.float()).to(bulk_dtype)
        audio_embeds = self.project_audio(weights)
        hidden_states = video_embeds.new_zeros((layout.sequence_length, self.hidden_size))
        if layout.text_indices.numel():
            hidden_states.index_copy_(0, layout.text_indices, self.prepare_text(weights, prompt_embeds))
        hidden_states.index_copy_(0, layout.audio_indices, audio_embeds)
        hidden_states.index_copy_(0, layout.video_indices, video_embeds)
        return hidden_states, self.prepare_rope()

    def infer(self, weights, prompt_embeds):
        layout = self.scheduler.layout
        hidden_states, rotary_emb = self.prepare_inputs(weights, prompt_embeds)
        temb = None
        if not self.use_adaln_cache:
            # ADALN CACHE SYNC: Any change to this time-MLP sequence, activation,
            # or dtype must also be made in the offline AdaLN cache builder and
            # followed by regenerating the cache when cached values can change.
            temb = timestep_embedding(self.scheduler.unique_timesteps, self.freq_dim)
            temb = weights.time_linear_2.apply(F.silu(weights.time_linear_1.apply(temb.float())))
        timestep_indices = self.scheduler.timestep_indices
        adaln_indices = timestep_indices * 3 + layout.token_tags.clamp(min=0)

        return MiniMaxH3PreInferOutput(
            hidden_states=hidden_states,
            cu_seqlens=None if self.config.get("seq_parallel", False) else self._cu_seqlens(hidden_states, "attn_type"),
            temb=temb,
            timestep_indices=timestep_indices,
            adaln_indices=adaln_indices,
            rotary_emb=rotary_emb,
            video_indices=layout.video_indices,
            audio_indices=layout.audio_indices,
            text_indices=layout.text_indices,
        )


class MiniMaxH3AVPreInfer(MiniMaxH3PreInfer):
    """The AV denoising loop keeps the same prompt and positions for every step."""

    def _input_shard(self):
        cpu, layout = self.scheduler.layout_cpu, self.scheduler.layout
        group = self.config["device_mesh"].get_group(mesh_dim="seq_p")
        rows = packed_row_slice(layout.sequence_length, group)
        bounds = torch.tensor([rows.start, rows.stop], device="cpu")

        def local_indices(cpu_indices, indices):
            # Each modality stays ordered even when reference rows interleave.
            start, stop = torch.searchsorted(cpu_indices, bounds).tolist()
            source = slice(start, stop)
            return source, indices[source] - rows.start

        video = local_indices(cpu.video_indices, layout.video_indices)
        audio = local_indices(cpu.audio_indices, layout.audio_indices)
        text = local_indices(cpu.text_indices, layout.text_indices)
        return rows.stop - rows.start, video, audio, text

    def prepare_inputs(self, weights, prompt_embeds):
        if not self.config.get("seq_parallel", False):
            return super().prepare_inputs(weights, prompt_embeds)
        scheduler = self.scheduler
        if scheduler.input_shard is None:
            scheduler.input_shard = self._input_shard()
        length, video, audio, text = scheduler.input_shard
        dtype = GET_DTYPE()
        video_source, video_rows = video
        # A complete video shard is already in packed order, without padding.
        if video_rows.numel() == length:
            return weights.proj_in.apply(scheduler.video_latents[video_source].float()).to(dtype), self.prepare_rope()

        hidden = scheduler.video_latents.new_zeros((length, self.hidden_size), dtype=dtype)
        for (source, target), latents, projection in (
            (video, scheduler.video_latents, weights.proj_in),
            (audio, scheduler.audio_latents, weights.audio_proj_in),
        ):
            if target.numel():
                hidden.index_copy_(0, target, projection.apply(latents[source].float()).to(dtype))
        source, target = text
        if target.numel():
            hidden.index_copy_(0, target, self.prepare_text(weights, prompt_embeds)[source])
        return hidden, self.prepare_rope()

    def prepare_text(self, weights, prompt_embeds):
        if self.scheduler.refined_text_embeds is None:
            self.scheduler.refined_text_embeds = super().prepare_text(weights, prompt_embeds)
        return self.scheduler.refined_text_embeds

    def prepare_rope(self):
        if self.scheduler.rotary_emb is None:
            self.scheduler.rotary_emb = super().prepare_rope()
        return self.scheduler.rotary_emb
