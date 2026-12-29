import math

import torch
import torch.distributed as dist
import torch.nn.functional as F

from lightx2v.models.networks.kandinsky_s2v.infer.blocks import attention, feed_forward
from lightx2v.models.networks.kandinsky_s2v.infer.module_io import KandinskyS2VPreInferOutput
from lightx2v.models.networks.kandinsky_s2v.infer.utils import (
    FrameAlignedPlan,
    RoPE1D,
    RoPE3D,
    audio_group_index,
    audio_rope_pos,
    get_freqs,
    layer_norm,
)

# Per-axis RoPE scale of the 512 px resolution buckets.
ROPE_SCALE_FACTOR = (1.0, 2.0, 2.0)
AUDIO_ROPE_MAX_POS = 1024


def embed(weights, x):
    x = weights.in_layer.apply(x)
    return layer_norm(x, weights.norm_weight.tensor, weights.norm_bias.tensor).type_as(x)


def patch_embed(weights, x, patch_size):
    """``[T, H, W, C]`` latents -> ``[tokens, model_dim]`` and the token grid."""
    p_t, p_h, p_w = patch_size
    duration, height, width, channels = x.shape
    grid = (duration // p_t, height // p_h, width // p_w)
    x = x.view(grid[0], p_t, grid[1], p_h, grid[2], p_w, channels).permute(0, 2, 4, 1, 3, 5, 6).flatten(3, 6)
    return weights.apply(x.flatten(0, 2)), grid


class KandinskyS2VPreInfer:
    """Builds one denoising step's conditions and the packed ``[memory | reference | noisy]`` visual sequence."""

    def __init__(self, config, seq_p_group=None):
        self.config = config
        head_dim = sum(config["axes_dims"])
        self.num_heads = config["num_heads"]
        self.patch_size = tuple(config["patch_size"])
        self.frame_buckets = tuple(config["frame_buckets"])
        self.memory_coefs = (config["patch_proj1x_coef"], config["patch_proj2x_coef"], config["patch_proj4x_coef"])
        self.index_rope_ref_image = config["index_rope_ref_image"]
        self.time_freqs = get_freqs(config["model_dim"] // 2)
        self.text_rope = RoPE1D(head_dim, config["text_rope_max_pos"])
        self.audio_rope = RoPE1D(head_dim, AUDIO_ROPE_MAX_POS)
        self.visual_rope = RoPE3D(config["axes_dims"])
        self.seq_p_group = seq_p_group

    def set_scheduler(self, scheduler):
        self.scheduler = scheduler

    def embed_time(self, weights, timestep):
        args = torch.outer(timestep.float(), self.time_freqs.to(timestep.device))
        time_embed = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return weights.time_out.apply(F.silu(weights.time_in.apply(time_embed)))

    def text_block(self, weights, x, time_embed, rope):
        attn_params, ff_params = weights.modulation.apply(F.silu(time_embed)).chunk(2, dim=-1)
        shift, scale, gate = attn_params.chunk(3, dim=-1)
        out = (layer_norm(x) * (scale + 1.0) + shift).type_as(x)
        out = attention(weights.self_attention, out, self.num_heads, rope=rope)
        x = (x.float() + gate * out.float()).type_as(x)
        shift, scale, gate = ff_params.chunk(3, dim=-1)
        out = (layer_norm(x) * (scale + 1.0) + shift).type_as(x)
        out = feed_forward(weights.feed_forward, out)
        return (x.float() + gate * out.float()).type_as(x)

    def audio_block(self, weights, x, rope):
        out = layer_norm(x, weights.self_attention_norm_weight.tensor, weights.self_attention_norm_bias.tensor).type_as(x)
        x = x + attention(weights.self_attention, out, self.num_heads, rope=rope)
        out = layer_norm(x, weights.feed_forward_norm_weight.tensor, weights.feed_forward_norm_bias.tensor).type_as(x)
        return x + feed_forward(weights.feed_forward, out)

    def memory_rope_pos(self, memory, device):
        """Positions of the ``[1x, 2x, 4x]`` FramePack memory, which sits at negative temporal indices."""
        bounds = [0, *torch.tensor(self.frame_buckets).cumsum(0).tolist()]
        positions = []
        for i, (buffer, coef) in enumerate(zip(memory, self.memory_coefs)):
            height, width = buffer.shape[1] // self.patch_size[1], buffer.shape[2] // self.patch_size[2]
            positions.append(
                [
                    torch.arange(-bounds[i + 1], -bounds[i], coef[0], device=device),
                    torch.arange(0, height, coef[1], device=device),
                    torch.arange(0, width, coef[2], device=device),
                ]
            )
        return positions

    def embed_visual(self, weights, latents, reference, memory):
        device = latents.device
        visual, grid = patch_embed(weights.visual_embeddings, latents, self.patch_size)
        positions = [torch.arange(n, device=device) for n in grid]
        visual_rope = self.visual_rope(positions, ROPE_SCALE_FACTOR)
        ref, _ = patch_embed(weights.visual_embeddings, reference, self.patch_size)
        ref_rope = self.visual_rope([torch.tensor([self.index_rope_ref_image], device=device), *positions[1:]], ROPE_SCALE_FACTOR)

        projections = (weights.visual_embeddings_proj1x, weights.visual_embeddings_proj2x, weights.visual_embeddings_proj4x)
        parts = []
        for projection, buffer, coef, pos in zip(projections, memory, self.memory_coefs, self.memory_rope_pos(memory, device)):
            patch = tuple(p * c for p, c in zip(self.patch_size, coef))
            parts.append((patch_embed(projection, buffer, patch)[0], self.visual_rope(pos, ROPE_SCALE_FACTOR)))
        # Packed coarsest first: 4x, 2x, 1x.
        memory_embed = torch.cat([embed for embed, _ in reversed(parts)])
        memory_rope = torch.cat([rope for _, rope in reversed(parts)])

        mask = weights.mask_embeddings.tensor
        sequence = torch.cat([memory_embed + mask[2], ref + mask[1], visual + mask[0]])
        rope = torch.cat([memory_rope, ref_rope, visual_rope])
        num_clean = memory_embed.shape[0] + ref.shape[0]
        time_index = torch.cat(
            [
                torch.zeros(num_clean, dtype=torch.int32, device=device),
                torch.ones(visual.shape[0], dtype=torch.int32, device=device),
            ]
        )
        return sequence, rope, time_index, grid, num_clean

    def infer(self, weights, latents, timestep, condition):
        time_embed = self.embed_time(weights, timestep)
        time_embed_clean = self.embed_time(weights, torch.zeros_like(timestep))
        pooled = embed(weights.pooled_text, condition["pooled_prompt_embeds"])
        time_embed = time_embed + pooled
        # Row 0 modulates the clean memory and reference tokens (t = 0), row 1 the noisy ones.
        time_embed_full = torch.stack((time_embed_clean + pooled, time_embed), dim=1).flatten(0, 1)

        text = embed(weights.text, condition["prompt_embeds"])
        rope = self.text_rope(torch.arange(text.shape[0], device=text.device))
        for block in weights.text_blocks:
            text = self.text_block(block, text, time_embed, rope)

        duration = latents.shape[0] // self.patch_size[0]
        audio = embed(weights.audio, condition["audio"])
        rope = self.audio_rope(audio_rope_pos(audio.shape[0], duration, audio.device))
        for block in weights.audio_blocks:
            audio = self.audio_block(block, audio, rope)

        sequence, rope, time_index, grid, num_clean = self.embed_visual(weights, latents, condition["reference"], condition["memory"])
        local_start = 0
        seq_len = local_len = sequence.shape[0]
        if self.seq_p_group is not None:
            world_size, rank = dist.get_world_size(self.seq_p_group), dist.get_rank(self.seq_p_group)
            local_len = math.ceil(seq_len / world_size)
            padding = local_len * world_size - seq_len
            local_start = rank * local_len
            shard = slice(local_start, local_start + local_len)
            sequence = F.pad(sequence, (0, 0, 0, padding))[shard]
            rope = torch.cat([rope, rope.new_zeros(padding, *rope.shape[1:])])[shard]
            time_index = F.pad(time_index, (0, padding))[shard]
        kv_index, kv_mask = audio_group_index(audio.shape[0], duration, audio.device)
        plan = FrameAlignedPlan(local_start, min(local_start + local_len, seq_len), num_clean, duration, grid[1] * grid[2], kv_index, kv_mask)
        return KandinskyS2VPreInferOutput(
            visual=sequence,
            rope=rope,
            time_index=time_index,
            text=text,
            audio=audio,
            time_embed=time_embed,
            time_embed_full=time_embed_full,
            audio_plan=plan,
            visual_shape=grid,
            seq_len=seq_len,
        )
