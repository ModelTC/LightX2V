import torch
import torch.nn.functional as F

from lightx2v.common.transformer_infer.transformer_infer import BaseTransformerInfer
from lightx2v.utils.envs import GET_DTYPE
from lightx2v_platform.base.global_var import AI_DEVICE


def situ(hidden, gate):
    return (4 * torch.tanh(gate / 4) * torch.sigmoid(gate)) * (25 * torch.tanh(hidden / 25))


def attention(block, q, k, v, heads, rope, group=None, valid_len=None):
    q = block.q_norm.apply(q.unflatten(-1, (heads, -1)))
    k = block.k_norm.apply(k.unflatten(-1, (heads, -1)))
    v = v.unflatten(-1, (heads, -1))
    q, k = block.rope.apply(q, k, rope)
    if group is not None:
        output, _ = block.ulysses.apply(q, k, v, attention_module=block.attn, seq_p_group=group, valid_seq_len=valid_len)
        return output
    return block.attn.apply(q, k, v, max_seqlen_q=q.shape[0], max_seqlen_kv=k.shape[0], causal=False)


class MossPreInfer:
    def __init__(self, config):
        self.heads = config["num_heads"]
        bands = config["dim"] // self.heads // 8
        # The checkpoint's derived RoPE frequencies must never round through BF16.
        self.bands = (1 / (config["rope_base"] ** (torch.arange(bands, dtype=torch.float32, device="cpu") / bands))).to(AI_DEVICE)
        half = config["freq_dim"] // 2
        self.time_freq = 10000 ** (-torch.arange(half, dtype=torch.float64, device=AI_DEVICE) / half)

    def set_scheduler(self, scheduler):
        self.scheduler = scheduler

    def rotary(self, height, width, length):
        y, x = torch.meshgrid(torch.arange(height, device=AI_DEVICE), torch.arange(width, device=AI_DEVICE), indexing="ij")
        # Image tokens precede text, but their second-axis position follows the last text token.
        positions = torch.zeros(height * width + length, 4, device=AI_DEVICE, dtype=torch.float32)
        image = positions[: height * width]
        image[:, 1] = length
        image[:, 2] = y.flatten() - (height - 1) / 2
        image[:, 3] = x.flatten() - (width - 1) / 2
        positions[height * width :, 1] = torch.arange(length, device=AI_DEVICE)
        phase = (positions.unsqueeze(-1) * self.bands).flatten(1)
        return phase.cos().to(GET_DTYPE()), phase.sin().to(GET_DTYPE())

    def condition(self, weights, context):
        height, width = self.scheduler.latents.shape[-2:]
        rope = self.rotary(height, width, context.shape[0])
        text_rope = tuple(t[height * width :] for t in rope)
        x = weights.text.apply(context)
        for block in weights.text_blocks:
            q, k, v = block.qkv.apply(block.norm1.apply(x)).chunk(3, dim=-1)
            x = x + block.proj.apply(attention(block, q, k, v, self.heads, text_rope))
            y = block.norm2.apply(x)
            x = x + block.ffn_down.apply(situ(block.ffn_up.apply(y), block.ffn_gate.apply(y)))
        return x, rope

    def infer(self, weights):
        phase = self.scheduler.timestep.double() * self.time_freq
        embedding = torch.cat((phase.cos(), phase.sin())).float().to(GET_DTYPE()).unsqueeze(0)
        time = weights.time_out.apply(F.silu(weights.time_in.apply(embedding)))
        image = self.scheduler.latents[0].flatten(1).T.to(GET_DTYPE()).contiguous()
        return weights.image.apply(image), time, weights.modulation.apply(time).chunk(6, dim=-1)


class MossTransformerInfer(BaseTransformerInfer):
    def __init__(self, config):
        self.heads = config["num_heads"]
        self.group = config["device_mesh"].get_group("seq_p") if config.get("seq_parallel", False) else None
        self.init_compile(config)

    def infer_block(self, block, x, rope, modulation, valid_len):
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation
        y = block.norm1.apply(x) * (1 + scale_a) + shift_a
        attn = attention(block, block.q.apply(y), block.k.apply(y), block.v.apply(y), self.heads, rope, self.group, valid_len)
        x = x + block.o.apply(attn) * gate_a
        y = block.norm2.apply(x) * (1 + scale_f) + shift_f
        hidden, gate = block.ffn_up_gate.apply(y).chunk(2, dim=-1)
        return x + block.ffn_down.apply(situ(hidden, gate)) * gate_f

    def infer(self, weights, x, rope, modulation, valid_len, skip_layers):
        for index, block in enumerate(weights.blocks):
            if index not in skip_layers:
                x = self.run_block(index, block, x, rope, modulation, valid_len)
        return x


class MossPostInfer:
    def set_scheduler(self, scheduler):
        self.scheduler = scheduler

    def infer(self, weights, x, time):
        shift, scale = weights.modulation.apply(time).chunk(2, dim=-1)
        x = weights.norm.apply(x) * (1 + scale) + shift
        return weights.out.apply(x).T.reshape_as(self.scheduler.latents).float()
