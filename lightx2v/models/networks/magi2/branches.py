# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 grouped-query attention and head-sharded experts."""

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from lightx2v_platform.ops.magi2 import ROUTE_NORM_EPS, get_op
from lightx2v_platform.ops.magi2.attention import flash_attention

from . import torch_attention
from .kernels import _get_process_group, magi2_fa3_sink_attn_qkv_op, register_process_group
from .layers import GroupedLinear, RMSNorm, swiglu7, swiglu7_pair


def _exchange(send, group):
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=group)
    return recv


def _to_heads(x, group):
    if group is None:
        return x
    rows, heads, dim = x.shape
    size = dist.get_world_size(group)
    send = x.view(rows, size, heads // size, dim).transpose(0, 1).contiguous()
    return _exchange(send, group).flatten(0, 1)


def _to_rows(x, group):
    if group is None:
        return x
    size = dist.get_world_size(group)
    send = x.unflatten(0, (size, -1)).contiguous()
    return _exchange(send, group).transpose(0, 1).flatten(1, 2)


@torch.library.custom_op("lightx2v::magi2_sink_attention", mutates_args=())
def _sink_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sinks: torch.Tensor, valid: int, group_key: int) -> torch.Tensor:
    group = _get_process_group(group_key)
    q, k, v = (_to_heads(t, group) for t in (q, k, v))
    live = q[:valid], k[:valid], v[:valid]
    result = flash_attention(*live, with_lse=True)
    out, lse = torch_attention.attention_with_lse(*live) if result is None else result
    # The published model applies sinks after rounding the attention output to BF16.
    weight = torch.sigmoid(lse - sinks)
    scaled = (out.float() * weight.unsqueeze(-1)).to(q.dtype)
    if valid < q.size(0):
        scaled = F.pad(scaled, (0, 0, 0, 0, 0, q.size(0) - valid))
    return _to_rows(scaled, group)


@_sink_attention.register_fake
def _sink_attention_fake(q, k, v, sinks, valid, group_key):
    return torch.empty_like(q, memory_format=torch.contiguous_format)


def _rotate(x, rope):
    sin, cos = rope[:, None].float().chunk(2, dim=-1)
    half = sin.size(-1)
    a, b, tail = x.split((half, half, x.size(-1) - 2 * half), dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin, tail), dim=-1).bfloat16()


class Attention(nn.Module):
    def __init__(self, arch, num_modality, sp_group):
        super().__init__()
        hidden, dim = arch.hidden_size, arch.head_dim
        heads, kv_heads = arch.num_heads_q, arch.num_heads_kv
        self.qkv_sizes = (heads * dim, kv_heads * dim, kv_heads * dim)
        self.dim = dim
        self.heads = heads
        self.kv_heads = kv_heads
        self.backend = arch.attention_backend
        self.group_key = register_process_group(sp_group)
        size = dist.get_world_size(sp_group) if sp_group is not None else 1
        rank = dist.get_rank(sp_group) if sp_group is not None else 0
        self.local_heads = heads // size
        self.head_start = rank * self.local_heads

        self.pre_norm = RMSNorm(hidden, num_modality)
        self.linear_g = GroupedLinear(hidden, heads, num_modality, dtype=torch.float32)
        self.linear_qkv = GroupedLinear(hidden, sum(self.qkv_sizes), num_modality)
        self.linear_proj = GroupedLinear(heads * dim, hidden, num_modality)
        self.q_norm = RMSNorm(dim, num_modality, out_dtype=torch.float32)
        self.k_norm = RMSNorm(dim, num_modality, out_dtype=torch.float32)
        self.sinks = nn.Parameter(torch.empty(heads, dtype=torch.float32))

    def forward(self, x, rope, ctx):
        x = self.pre_norm(x, ctx.sizes)
        gate = self.linear_g(x.float(), ctx.sizes)
        qkv = self.linear_qkv(x, ctx.sizes)
        sinks = self.sinks.narrow(0, self.head_start, self.local_heads)
        # Projections use modality order. RoPE and padding use sequence order.
        if self.backend == "fused":
            out = magi2_fa3_sink_attn_qkv_op(
                qkv[ctx.inv_perm],
                gate[ctx.inv_perm],
                self.q_norm.weight,
                self.k_norm.weight,
                rope,
                ctx.modality,
                sinks,
                ctx.valid,
                self.q_norm.num_modality,
                self.heads,
                self.kv_heads,
                self.dim,
                self.q_norm.eps,
                self.dim**-0.5,
                self.group_key,
            )
            return self.linear_proj(out[ctx.perm], ctx.sizes)

        q, k, v = qkv.split(self.qkv_sizes, dim=-1)
        q = self.q_norm(q.unflatten(-1, (-1, self.dim)), ctx.sizes)
        k = self.k_norm(k.unflatten(-1, (-1, self.dim)), ctx.sizes)
        q = _rotate(q[ctx.inv_perm], rope)
        k = _rotate(k[ctx.inv_perm], rope)
        v = v.unflatten(-1, (-1, self.dim))[ctx.inv_perm]
        out = _sink_attention(q, k, v, sinks, ctx.valid, self.group_key)
        gated = out[ctx.perm].float() * gate.sigmoid().unsqueeze(-1)
        return self.linear_proj(gated.flatten(1).bfloat16(), ctx.sizes)


def _route(x, router, bias, top_k, scale):
    heads, dim = x.shape[1:]
    logits = torch.einsum("shd,hed->hse", x.float(), router.view(heads, -1, dim))
    scores = logits.sigmoid()
    ids = (scores + bias.view(heads, 1, -1)).topk(top_k, dim=-1).indices
    probs = F.normalize(scores.gather(-1, ids), p=1, dim=-1, eps=ROUTE_NORM_EPS)
    return probs * scale, ids


@torch.library.custom_op("lightx2v::magi2_routed_experts", mutates_args=())
def _routed_experts(
    x: torch.Tensor, router: torch.Tensor, bias: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor, top_k: int, scale: float, group_key: int, backend: str = "torch", chunk_size: int = 0
) -> torch.Tensor:
    group = _get_process_group(group_key)
    x = _to_heads(x, group)
    probs, ids = _route(x, router, bias, top_k, scale)
    if backend == "grouped":
        grouped_moe = get_op(x, "grouped_moe")
        if grouped_moe is None:
            raise RuntimeError(f"Grouped MAGI-2 experts are unavailable on {x.device}")
        return _to_rows(grouped_moe(x, ids, probs, gate_up, down, chunk_size), group)
    experts = gate_up.size(0) // x.size(1)
    out = torch.zeros_like(x, dtype=torch.float32)
    for head in range(x.size(1)):
        flat = ids[head].flatten()
        order = flat.argsort(stable=True)
        rows = order // top_k
        weights = probs[head].flatten()[order]
        packed = x[:, head].index_select(0, rows)
        counts = torch.bincount(flat, minlength=experts).tolist()
        for i, chunk in enumerate(packed.split(counts)):
            if not chunk.numel():
                continue
            expert = head * experts + i
            gate, up = gate_up[expert].chunk(2)
            hidden = swiglu7_pair(F.linear(chunk, gate), F.linear(chunk, up)).to(x.dtype)
            chunk.copy_(F.linear(hidden, down[expert]))
        # Accumulate each token's experts in ascending order. Atomic index_add_ changes BF16 rounding between runs.
        slots = rows.argsort(stable=True).view(-1, top_k)
        for idx in slots.unbind(1):
            out[:, head].add_(packed.index_select(0, idx).float() * weights[idx, None])
    return _to_rows(out.to(x.dtype), group)


@_routed_experts.register_fake
def _routed_experts_fake(x, router, bias, gate_up, down, top_k, scale, group_key, backend="torch", chunk_size=0):
    return torch.empty_like(x)


class MultiHeadMoE(nn.Module):
    def __init__(self, arch, width, sp_group):
        super().__init__()
        size = dist.get_world_size(sp_group) if sp_group is not None else 1
        self.group_key = register_process_group(sp_group)
        self.heads = arch.num_heads
        self.top_k = arch.top_k
        self.scale = arch.route_scale
        self.backend = arch.moe_backend
        self.chunk_size = arch.moe_chunk_size
        experts = (self.heads // size) * arch.num_experts
        dim, mid = width // self.heads, arch.expert_intermediate_size
        self.router = nn.Linear(dim, experts, bias=False, dtype=torch.float32)
        self.router.register_buffer("expert_bias", torch.zeros(experts, dtype=torch.float32))
        self.W_gate_up = nn.Parameter(torch.empty(experts, 2 * mid, dim, dtype=torch.bfloat16))
        self.W_down = nn.Parameter(torch.empty(experts, dim, mid, dtype=torch.bfloat16))

    def forward(self, x):
        out = _routed_experts(
            x.unflatten(-1, (self.heads, -1)), self.router.weight, self.router.expert_bias, self.W_gate_up, self.W_down, self.top_k, self.scale, self.group_key, self.backend, self.chunk_size
        )
        return out.flatten(1)


@torch.library.custom_op("lightx2v::magi2_expert_sum", mutates_args=())
def _expert_sum(routed: torch.Tensor, shared: torch.Tensor, specific: torch.Tensor) -> torch.Tensor:
    # Round shared + specific to BF16 before adding the routed expert.
    return routed + (shared + specific)


@_expert_sum.register_fake
def _expert_sum_fake(routed, shared, specific):
    return torch.empty_like(routed)


class MoELayer(nn.Module):
    def __init__(self, arch, sp_group):
        super().__init__()
        hidden = arch.hidden_size
        width = arch.split_merge_intermediate_size or hidden
        shared = arch.shared_expert_intermediate_size
        specific = arch.modality_specific_expert_intermediate_size
        self.pre_norm = RMSNorm(hidden, 3)
        self.fused = arch.fused_ops
        self.split_linear = GroupedLinear(hidden, width)
        self.merge_linear = GroupedLinear(width, hidden)
        self.moe_mlp = MultiHeadMoE(arch, width, sp_group)
        self.shared_gate_up_proj = GroupedLinear(hidden, 2 * shared)
        self.shared_down_proj = GroupedLinear(shared, hidden)
        self.modality_gate_up_proj = GroupedLinear(hidden, 2 * specific, 3)
        self.modality_down_proj = GroupedLinear(specific, hidden, 3)

    def forward(self, x, ctx):
        x = self.pre_norm(x, ctx.sizes)
        routed = self.merge_linear(self.moe_mlp(self.split_linear(x)))
        shared = self.shared_down_proj(swiglu7(self.shared_gate_up_proj(x), self.fused).to(x.dtype))
        specific = swiglu7(self.modality_gate_up_proj(x, ctx.sizes), self.fused).to(x.dtype)
        specific = self.modality_down_proj(specific, ctx.sizes)
        if torch.compiler.is_compiling():
            return _expert_sum(routed, shared, specific)
        return routed + (shared + specific)
