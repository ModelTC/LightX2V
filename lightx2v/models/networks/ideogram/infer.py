import math

import torch
import torch.nn.functional as F

from lightx2v.common.offload.event_manager import EventSlotWeightAsyncStreamManager
from lightx2v.common.transformer_infer.transformer_infer import BaseTransformerInfer
from lightx2v.utils.envs import GET_DTYPE
from lightx2v_platform.base.global_var import AI_DEVICE


def grid_positions(height, width, offset):
    rows, cols = torch.meshgrid(torch.arange(height, device=AI_DEVICE), torch.arange(width, device=AI_DEVICE), indexing="ij")
    return torch.stack((torch.zeros_like(rows), rows, cols), dim=-1).reshape(-1, 3) + offset


def position_ids(text_length, ref_grids, output_grid):
    positions = [torch.arange(text_length, device=AI_DEVICE)[:, None].expand(-1, 3)]
    offset = text_length
    for height, width in ref_grids:
        positions.append(grid_positions(height, width, offset))
        offset += max(height, width) + 1
    positions.append(grid_positions(*output_grid, 65536))
    return torch.cat(positions)


class IdeogramPreInfer:
    def __init__(self, config):
        self.dtype = GET_DTYPE()
        head_dim = config["attention_head_dim"]
        # Keep frequencies in FP32. The large output grid offset amplifies even small rounding errors.
        self.inv_freq = (1 / (config["rope_theta"] ** (torch.arange(0, head_dim, 2).float() / head_dim))).to(AI_DEVICE)
        axes = torch.zeros(head_dim // 2, dtype=torch.long)
        for axis in (1, 2):
            axes[axis : 3 * config["mrope_section"][axis] : 3] = axis
        self.axes = axes.to(AI_DEVICE)
        half = config["num_attention_heads"] * head_dim // 2
        self.time_freq = torch.exp(torch.arange(half, dtype=torch.float32, device=AI_DEVICE) * (-math.log(1e4) / (half - 1)))

    def set_scheduler(self, scheduler):
        self.scheduler = scheduler

    def prepare(self, weights, text, references, output_grid):
        image_role, ref_role = weights.image_indicator.tensor, weights.ref_indicator.tensor
        text = weights.text_proj.apply(weights.text_norm.apply(text)) + image_role[0] + ref_role[0]
        condition = [text]
        grids = []
        for reference in references:
            grids.append(reference.shape[:2])
            condition.append(weights.ref_proj.apply(reference.flatten(0, 1)) + image_role[0] + ref_role[1])

        positions = position_ids(len(text), grids, output_grid)
        angles = positions.index_select(1, self.axes).float() * self.inv_freq
        return torch.cat(condition), angles.cos().to(self.dtype), angles.sin().to(self.dtype)

    def infer(self, weights, condition):
        i = self.scheduler.step_index
        t = self.scheduler.timesteps[i : i + 1].to(self.dtype).float()
        phase = (1e4 * t[:, None]) * self.time_freq
        embedding = torch.cat((phase.sin(), phase.cos()), dim=-1).to(self.dtype)
        embedding = weights.time_out.apply(F.silu(weights.time_in.apply(embedding)))
        modulation = F.silu(weights.adaln_proj.apply(embedding))
        image = weights.input_proj.apply(self.scheduler.latents.to(self.dtype)) + weights.image_indicator.tensor[1] + weights.ref_indicator.tensor[0]
        return torch.cat((condition, image)), modulation


class IdeogramTransformerInfer(BaseTransformerInfer):
    def __init__(self, config, seq_p_group):
        self.init_compile(config)
        self.heads = config["num_attention_heads"]
        self.head_dim = config["attention_head_dim"]
        self.seq_p_group = seq_p_group
        self.offload_manager = EventSlotWeightAsyncStreamManager("block") if config.get("cpu_offload", False) else None

    def infer_block(self, block, x, modulation, cos, sin, valid_length):
        attn_scale, attn_gate, ffn_scale, ffn_gate = block.modulation.apply(modulation).chunk(4, dim=-1)
        h = block.attention_norm1.apply(x) * (1 + attn_scale)
        shape = (h.shape[0], self.heads, self.head_dim)
        q = block.norm_q.apply(block.to_q.apply(h).view(shape))
        k = block.norm_k.apply(block.to_k.apply(h).view(shape))
        q, k = block.rope.apply(q, k, (cos, sin))
        v = block.to_v.apply(h).view(shape)
        if self.seq_p_group is None:
            attention = block.attention.apply(q, k, v, max_seqlen_q=len(q), max_seqlen_kv=len(k))
        else:
            attention, _ = block.ulysses.apply(q, k, v, attention_module=block.attention, seq_p_group=self.seq_p_group, valid_seq_len=valid_length)
        x = x + attn_gate.tanh() * block.attention_norm2.apply(block.to_out.apply(attention))
        h = block.ffn_norm1.apply(x) * (1 + ffn_scale)
        h = block.w2.apply(F.silu(block.w1.apply(h)) * block.w3.apply(h))
        return x + ffn_gate.tanh() * block.ffn_norm2.apply(h)

    def infer(self, blocks, x, modulation, cos, sin, valid_length):
        def run(index, block, hidden_states):
            return self.run_block(index, block, hidden_states, modulation, cos, sin, valid_length)

        if self.offload_manager is not None:
            return self.offload_manager.run_blocks(blocks, (), x, run)
        for index, block in enumerate(blocks):
            x = run(index, block, x)
        return x


class IdeogramPostInfer:
    def set_scheduler(self, scheduler):
        self.scheduler = scheduler

    def infer(self, weights, x, modulation):
        image = x[-len(self.scheduler.latents) :]
        scale = 1 + weights.modulation.apply(F.silu(modulation))
        return weights.linear.apply(weights.norm.apply(image) * scale).float()
