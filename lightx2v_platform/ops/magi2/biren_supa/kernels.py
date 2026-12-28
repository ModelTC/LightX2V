# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 routing, attention and residual operations for Biren BR166M."""

from __future__ import annotations

import os
from itertools import accumulate

import torch
import torch.nn.functional as F

from lightx2v_platform.ops.a2a.biren_supa import ScclUlyssesA2A

# transfer_to_supa can report is_cuda=True for SUPA tensors.
triton_enabled = False
clone_mhc_views = True


def is_current_stream_capturing():
    return False


def _sp_exchange(send, group, quant_scheme, exchange=None):
    if quant_scheme:
        raise ValueError("MAGI-2 on BR166M does not support quantized SP communication")
    if exchange is not None:
        return exchange.start(send)()
    return ScclUlyssesA2A.exchange(send, group)[0]


def _mix_input_streams(gate, streams):
    return (gate.unsqueeze(-1) * streams).sum(dim=1)


def _mix_output_streams(m, streams, post, block_out):
    mixed = (m.unsqueeze(-1) * streams.unsqueeze(1)).sum(dim=2)
    return mixed + post.unsqueeze(-1) * block_out.unsqueeze(1)


def magi2_swiglu7_interleaved_op(x: torch.Tensor) -> torch.Tensor:
    from lightx2v.models.networks.magi2.kernels import SWIGLU7_ALPHA, SWIGLU7_LIMIT, _swiglu7_interleaved_torch

    if x.dtype != torch.bfloat16 or x.numel() == 0:
        return _swiglu7_interleaved_torch(x)
    pairs = x.view(*x.shape[:-1], -1, 2)
    gate = pairs[..., 0].clamp(max=SWIGLU7_LIMIT)
    up = pairs[..., 1].clamp(min=-SWIGLU7_LIMIT, max=SWIGLU7_LIMIT)
    return gate * torch.sigmoid(gate * SWIGLU7_ALPHA) * (up + 1.0)


def get_gate_bf16x3(gate_fp32: torch.Tensor) -> torch.Tensor:
    # SUPA routes directly with the FP32 gate.
    return gate_fp32


def _expert_batches(counts, max_group, max_tokens, chunk):
    """Group similarly sized experts, splitting hot experts to bound BMM workspace."""
    offsets = list(accumulate(counts, initial=0))
    active = sorted((e for e, n in enumerate(counts) if n), key=counts.__getitem__)
    batch = []
    for expert in active:
        n = counts[expert]
        # Dual-die BMM requires even padded row counts.
        if batch and (len(batch) == max_group or (len(batch) + 1) * (n + n % 2) > max_tokens or n > chunk):
            yield batch
            batch = []
        start, end = offsets[expert : expert + 2]
        if n > chunk:
            for i in range(start, end, chunk):
                yield [(expert, i, min(i + chunk, end))]
        else:
            batch.append((expert, start, end))
    if batch:
        yield batch


def _run_expert_batch(batch, tokens, order, src, w13, w2, out, quantized):
    device = tokens.device
    rows = max(end - start for _, start, end in batch)
    rows += rows % 2
    # The last token is zero padding. Pack and scatter on device with one index tensor each.
    gather = torch.full((len(batch), rows), tokens.size(0) - 1, dtype=torch.long)
    destinations, valid = [], []
    for j, (_, start, end) in enumerate(batch):
        gather[j, : end - start] = src[start:end]
        destinations.append(order[start:end])
        valid.append(torch.arange(j * rows, j * rows + end - start, dtype=torch.long))
    indices = gather.flatten().to(device, non_blocking=True)
    x = tokens.index_select(0, indices).view(len(batch), rows, tokens.size(-1))

    direct = len(batch) == 1 and quantized
    ids = None if direct else torch.tensor([e for e, _, _ in batch], device=device, dtype=torch.long)

    def select_weight(weight):
        if direct:
            expert = batch[0][0]
            return weight[expert : expert + 1]
        selected = weight.index_select(0, ids)
        return selected if quantized else selected.transpose(1, 2).contiguous()

    projected = torch.bmm(x, select_weight(w13))
    del x
    activated = magi2_swiglu7_interleaved_op(projected)
    del projected
    result = torch.bmm(activated, select_weight(w2)).view(-1, tokens.size(-1))
    if len(batch) > 1 or len(destinations[0]) < rows:
        result = result.index_select(0, torch.cat(valid).to(device, non_blocking=True))
    out.index_copy_(0, torch.cat(destinations).to(device, non_blocking=True), result)


def magi2_mh_moe_ranked_op(
    tokens: torch.Tensor,
    gate3: torch.Tensor,
    gate_fp32: torch.Tensor,
    expert_bias: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    score_func: str,
    num_heads: int,
    num_experts: int,
    w13_scale: torch.Tensor | None = None,
    w2_scale: torch.Tensor | None = None,
    activation_qmax: float | None = None,
    reference_precision: bool = False,
) -> torch.Tensor:
    """Route one head at a time to avoid dual-die transpose and slice-write errors."""
    import torch_br

    from lightx2v.models.networks.magi2.kernels import ROUTE_NORM_EPS

    n_tok, _, head_dim = tokens.shape
    if n_tok == 0:
        return torch.empty_like(tokens)
    quantized = w13.dtype == torch.int8
    if quantized:
        for weight, scale in ((w13, w13_scale), (w2, w2_scale)):
            if weight.dtype != torch.int8 or scale is None or scale.shape != (num_heads * num_experts, 1, weight.size(-1)):
                raise ValueError("MAGI-2 W8A16 experts require transposed INT8 weights with one scale per output channel")
    elif w13.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        raise ValueError("MAGI-2 on SUPA supports BF16 or W8A16 experts")

    max_group = max(1, int(os.environ.get("MAGI2_BIREN_MOE_GRP", "32")))
    max_tokens = max(2, int(os.environ.get("MAGI2_BIREN_MOE_MAX_GRP_TOKENS", "24576")))
    chunk = max(1, min(int(os.environ.get("MAGI2_BIREN_MOE_MAX_SINGLE_CHUNK", "4096")), max_tokens // 2 * 2))
    gate = gate_fp32.view(num_heads, num_experts, head_dim).float()
    bias = expert_bias.view(num_heads, num_experts)
    out_heads = []
    for h in range(num_heads):
        x = tokens[:, h, :].contiguous()
        logits = F.linear(x.float(), gate[h].contiguous())
        scores = F.softmax(logits, dim=-1) if score_func == "softmax" else logits.sigmoid()
        topk = torch.topk(scores + bias[h].unsqueeze(0), k=top_k, dim=-1).indices
        weights = scores.gather(-1, topk)
        del scores, logits
        if route_norm and top_k > 1:
            weights = F.normalize(weights, p=1, dim=-1, eps=ROUTE_NORM_EPS)
        weights = (weights * route_scale).bfloat16()

        sorted_experts, order = torch.sort(topk.flatten())
        counts = torch_br.supa_moe_bincount(sorted_experts.int(), None, num_experts, False).cpu().tolist()
        order = order.cpu()
        src = order // top_k
        padded = torch.cat([x.bfloat16(), x.new_zeros((1, head_dim), dtype=torch.bfloat16)], dim=0)
        experts = slice(h * num_experts, (h + 1) * num_experts)
        # Dequantize this head once. W8A16 is already in BMM [expert, input, output] layout.
        up, down = w13[experts], w2[experts]
        if quantized:
            up = up.bfloat16() * w13_scale[experts]
            down = down.bfloat16() * w2_scale[experts]
        out = padded.new_empty(n_tok * top_k, head_dim)
        for batch in _expert_batches(counts, max_group, max_tokens, chunk):
            _run_expert_batch(batch, padded, order, src, up, down, out, quantized)
        del up, down
        combined = (out.view(n_tok, top_k, head_dim) * weights.unsqueeze(-1)).sum(dim=1)
        out_heads.append(combined.to(tokens.dtype))

    return torch.stack(out_heads, dim=1)


def flash_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks_local: torch.Tensor | None,
    used_tokens: int,
    softmax_scale: float,
) -> torch.Tensor:
    """Apply attention sinks using the native SUPA softmax statistics."""
    import torch_br

    total_tokens, num_heads, head_dim = q.shape
    used = used_tokens if 0 < used_tokens <= total_tokens else total_tokens
    if used == 0:
        return torch.empty_like(q)

    num_kv = k.shape[1]
    q_h = q[:used].transpose(0, 1).contiguous()
    k_h = k[:used].transpose(0, 1)
    v_h = v[:used].transpose(0, 1)
    if num_kv != num_heads:
        g = num_heads // num_kv
        k_h = k_h.unsqueeze(1).expand(num_kv, g, used, head_dim).reshape(num_heads, used, head_dim).contiguous()
        v_h = v_h.unsqueeze(1).expand(num_kv, g, used, head_dim).reshape(num_heads, used, head_dim).contiguous()
    else:
        k_h = k_h.contiguous()
        v_h = v_h.contiguous()

    out_h, stats = torch_br.sueager_scaled_dot_product_attention_fwd(q_h, k_h, v_h, None, 0.0, False, float(softmax_scale))
    if sinks_local is not None:
        # Each die stores maxima followed by sums for its half of the heads.
        st_bb = torch.empty(stats.shape, dtype=stats.dtype, device=stats.device)
        st_bb.copy_(stats)
        st = st_bb.float()
        if num_heads >= 2 and num_heads % 2 == 0:
            st4 = st.view(2, 2, num_heads // 2, used)
            maxima = st4[:, 0].reshape(num_heads, used)
            sums = st4[:, 1].reshape(num_heads, used)
        else:
            maxima = st[:num_heads]
            sums = st[num_heads:]
        lse = maxima + torch.log(sums.clamp_min(1e-12))
        sink_scale = torch.sigmoid(lse - sinks_local.float().view(num_heads, 1))
        out_h = (out_h.float() * sink_scale.unsqueeze(-1)).to(q.dtype)

    out_bb = torch.empty((num_heads, used, head_dim), dtype=q.dtype, device=q.device)
    out_bb.copy_(out_h)
    out_used = out_bb.transpose(0, 1).contiguous()
    if used == total_tokens:
        return out_used
    result = torch.empty_like(q)
    result[:used].copy_(out_used)
    result[used:].zero_()
    return result
