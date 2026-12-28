# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 BF16 and per-channel FP8 operations for Moore Threads MUSA."""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from lightx2v_platform.ops.mm import w8a8

try:
    from mate import flash_attn_varlen_func as _mate_fa_func
except ImportError:
    _mate_fa_func = None

try:
    from mate.gemm import ragged_m_moe_gemm_16bit as _mate_ragged_moe_gemm_16bit
except ImportError:
    _mate_ragged_moe_gemm_16bit = None


@triton.jit
def _swiglu7_interleaved_kernel(x_ptr, out_ptr, n_pairs, alpha, limit, BLOCK_P: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    p_offs = pid * BLOCK_P + tl.arange(0, BLOCK_P)
    p_mask = p_offs < n_pairs
    e_offs = pid * (2 * BLOCK_P) + tl.arange(0, 2 * BLOCK_P)
    e_mask = e_offs < (2 * n_pairs)
    raw = tl.load(x_ptr + e_offs, mask=e_mask, other=0.0)
    g, u = tl.split(tl.reshape(raw, (BLOCK_P, 2)))
    g = tl.minimum(g.to(tl.float32), limit)
    u = tl.minimum(tl.maximum(u.to(tl.float32), -limit), limit)
    val = g * tl.sigmoid(alpha * g) * (u + 1.0)
    tl.store(out_ptr + p_offs, val.to(out_ptr.dtype.element_ty), mask=p_mask)


def swiglu7_interleaved(x: torch.Tensor) -> torch.Tensor:
    from lightx2v.models.networks.magi2.kernels import SWIGLU7_ALPHA, SWIGLU7_LIMIT

    if x.device.type == "cpu" or x.numel() == 0:
        dtype = x.dtype
        xf = x.float()
        gate, up = xf[..., ::2], xf[..., 1::2]
        gate = gate.clamp(max=SWIGLU7_LIMIT)
        up = up.clamp(min=-SWIGLU7_LIMIT, max=SWIGLU7_LIMIT)
        return (gate * torch.sigmoid(SWIGLU7_ALPHA * gate) * (up + 1.0)).to(dtype)
    if not x.is_contiguous():
        x = x.contiguous()
    out_shape = (*x.shape[:-1], x.shape[-1] // 2)
    out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
    n_pairs = out.numel()
    block_p = 1024
    _swiglu7_interleaved_kernel[(triton.cdiv(n_pairs, block_p),)](
        x,
        out,
        n_pairs,
        alpha=SWIGLU7_ALPHA,
        limit=SWIGLU7_LIMIT,
        BLOCK_P=block_p,
        num_warps=4,
    )
    return out


@triton.jit
def _weighted_combine_kernel(
    y_ptr,
    order_inv_ptr,
    weights_ptr,
    out_ptr,
    D: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Gather-sum TOP_K routed expert outputs per (head, token) in FP32 without scatter atomics."""
    th = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = col < D
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    base_route = th * TOP_K
    for k in tl.static_range(TOP_K):
        row = tl.load(order_inv_ptr + base_route + k).to(tl.int64)
        w = tl.load(weights_ptr + base_route + k).to(tl.float32)
        val = tl.load(y_ptr + row * D + col, mask=mask, other=0.0).to(tl.float32)
        acc += w * val
    tl.store(out_ptr + th * D + col, acc.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _expert_fp8_mm_kernel(
    x,
    w,
    x_scale,
    w_scale,
    ends,
    out,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Each expert owns a contiguous run of routed tokens, possibly empty."""
    expert = tl.program_id(1).to(tl.int64)
    start = tl.load(ends + expert - 1, mask=expert > 0, other=0)
    end = tl.load(ends + expert)
    col = tl.program_id(0) * BN + tl.arange(0, BN)
    channel = expert * N + col
    ws = tl.load(w_scale + channel, mask=col < N, other=0.0)
    for base in range(start, end, BM):
        row = base.to(tl.int64) + tl.arange(0, BM)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, K, BK):
            inner = k + tl.arange(0, BK)
            a = tl.load(x + row[:, None] * K + inner[None, :], (row[:, None] < end) & (inner[None, :] < K), other=0.0)
            b = tl.load(w + channel[:, None] * K + inner[None, :], (col[:, None] < N) & (inner[None, :] < K), other=0.0)
            acc = tl.dot(a, tl.trans(b), acc)
        xs = tl.load(x_scale + row, mask=row < end, other=0.0)
        scaled = acc * xs[:, None] * ws[None, :]
        tl.store(out + row[:, None] * N + col[None, :], scaled, (row[:, None] < end) & (col[None, :] < N))


def _grouped_gemm(x, weight, layout, x_scale=None, weight_scale=None):
    experts, n, k = weight.shape
    out = x.new_empty((x.shape[0], n), dtype=torch.bfloat16)
    if weight_scale is None:
        _mate_ragged_moe_gemm_16bit(x, weight, layout, out, gemm_mode="per_expert", major_a_mode="K", major_b_mode="K")
    else:
        _expert_fp8_mm_kernel[(triton.cdiv(n, 64), experts)](x, weight, x_scale, weight_scale, layout, out, n, k, 32, 64, 64)
    return out


def _swiglu7_fp8(gu):
    from lightx2v.models.networks.magi2.kernels import SWIGLU7_ALPHA, SWIGLU7_LIMIT, _swiglu7_fp8_kernel

    rows, width = gu.shape[0], gu.shape[1] // 2
    q = gu.new_empty((rows, width), dtype=torch.float8_e4m3fn)
    scale = gu.new_empty((rows, 1), dtype=torch.float32)
    _swiglu7_fp8_kernel[(rows,)](gu, q, scale, width, SWIGLU7_ALPHA, SWIGLU7_LIMIT, 448.0, triton.next_power_of_2(width), num_warps=8)
    return q, scale


def _routed_chunk(tokens, gate, expert_bias, w13, w2, top_k, route_scale, route_norm, score_func, num_heads, num_experts, w13_scale, w2_scale):
    num_tokens, _, head_dim = tokens.shape
    dev = tokens.device
    total_experts = num_heads * num_experts

    from lightx2v.models.networks.magi2.kernels import ROUTE_NORM_EPS

    # Route on the unquantized tokens in FP32.
    per_head = tokens.float().transpose(0, 1)  # [H, N, D]
    gate_t = gate.view(num_heads, num_experts, head_dim).transpose(1, 2).float()
    logits = torch.bmm(per_head, gate_t)  # [H, N, E]
    scores = F.softmax(logits, dim=-1) if score_func == "softmax" else logits.sigmoid()
    biased = scores + expert_bias.view(num_heads, 1, num_experts)
    topk_ids = torch.topk(biased, k=top_k, dim=-1, sorted=False)[1]  # [H, N, K]
    topk_weights = scores.gather(-1, topk_ids)
    del per_head, gate_t, logits, scores, biased
    if route_norm and top_k > 1:
        topk_weights = F.normalize(topk_weights, p=1, dim=-1, eps=ROUTE_NORM_EPS)
    topk_weights = (topk_weights * route_scale).contiguous()

    id_dtype = torch.int16 if total_experts <= 32767 else torch.int32
    head_offsets = (torch.arange(num_heads, device=dev, dtype=id_dtype) * num_experts).view(num_heads, 1, 1)
    global_ids = (topk_ids.to(id_dtype) + head_offsets).reshape(-1)
    del topk_ids
    order = torch.argsort(global_ids)
    sorted_ids = global_ids.index_select(0, order).to(torch.int32)
    counts = torch.bincount(sorted_ids, minlength=total_experts).to(torch.int32)

    per_head_bf16 = tokens.transpose(0, 1).contiguous().view(num_heads * num_tokens, head_dim).bfloat16()
    tok_idx = torch.div(order, top_k, rounding_mode="floor")
    fp8 = w13_scale is not None
    # MATE BF16 takes counts. The FP8 kernel indexes contiguous runs by
    # their exclusive ends, shared by the two expert projections.
    layout = counts.cumsum(0, dtype=torch.int32) if fp8 else counts
    if fp8:
        q, scale = w8a8.fp8_quantize(per_head_bf16)
        a = q.view(torch.uint8).index_select(0, tok_idx).view(q.dtype)
        a_scale = scale.index_select(0, tok_idx)
        del q, scale
    else:
        a, a_scale = per_head_bf16.index_select(0, tok_idx), None
    del per_head_bf16, tok_idx, global_ids, sorted_ids

    total_rows = order.numel()
    gu = _grouped_gemm(a, w13, layout, a_scale, w13_scale)
    del a, a_scale
    act, act_scale = _swiglu7_fp8(gu) if fp8 else (swiglu7_interleaved(gu), None)
    del gu
    y = _grouped_gemm(act, w2, layout, act_scale, w2_scale)
    del act, act_scale

    order_inv = torch.empty((total_rows,), dtype=torch.int32, device=dev)
    order_inv.scatter_(0, order, torch.arange(total_rows, device=dev, dtype=torch.int32))
    out_hn = torch.empty((num_heads * num_tokens, head_dim), dtype=tokens.dtype, device=dev)
    block_d = min(512, triton.next_power_of_2(head_dim))
    _weighted_combine_kernel[(num_heads * num_tokens, triton.cdiv(head_dim, block_d))](
        y,
        order_inv,
        topk_weights.reshape(-1),
        out_hn,
        D=head_dim,
        TOP_K=top_k,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out_hn.view(num_heads, num_tokens, head_dim).transpose(0, 1).contiguous()


def routed_moe(
    tokens: torch.Tensor,
    gate: torch.Tensor,
    expert_bias: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    score_func: str,
    num_heads: int,
    num_experts: int,
    w13_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
) -> torch.Tensor:
    """Route in FP32 and bound the temporary activations for long clips."""
    if tokens.shape[0] == 0:
        return torch.empty_like(tokens)
    fp8 = w13.dtype == torch.float8_e4m3fn
    args = (gate, expert_bias, w13, w2, top_k, route_scale, route_norm, score_func, num_heads, num_experts)
    if fp8 or w13_scale is not None or w2_scale is not None:
        head_dim, inter = tokens.shape[2], w13.shape[1] // 2
        if w13.shape != (num_heads * num_experts, inter * 2, head_dim) or w2.shape != (num_heads * num_experts, head_dim, inter):
            raise ValueError("MAGI-2 FP8 expert weights do not match the local router shard")
        for w, scale in ((w13, w13_scale), (w2, w2_scale)):
            if w.dtype != torch.float8_e4m3fn or not w.is_contiguous() or scale is None or scale.dtype != torch.float32 or scale.shape not in (w.shape[:2], (*w.shape[:2], 1)):
                raise ValueError("MAGI-2 FP8 experts require contiguous E4M3 weights and one FP32 scale per output channel")
    elif w13.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        raise ValueError("MAGI-2 on MUSA supports BF16 and per-channel FP8 experts")
    elif _mate_ragged_moe_gemm_16bit is None or os.environ.get("MAGI2_MOE_MATE", "1") == "0":
        from lightx2v.models.networks.magi2.kernels import _mh_moe_torch_fallback

        chunk = max(1, int(os.environ.get("MAGI2_MOE_FALLBACK_CHUNK_TOKENS", "32768")))
        if tokens.size(0) <= chunk:
            return _mh_moe_torch_fallback(tokens, *args)
        return torch.cat([_mh_moe_torch_fallback(part, *args) for part in tokens.split(chunk)])

    # Simultaneously live per expert row: BF16 gate/up and FP8 or BF16 activation.
    max_h_bytes = int(float(os.environ.get("MAGI2_MOE_MAX_H_GB", "1.6")) * (1024**3))
    bytes_per_token = num_heads * top_k * (w13.shape[1] // 2) * (5 if fp8 else 6)
    chunk = max(1, max_h_bytes // bytes_per_token)
    args = (
        gate,
        expert_bias,
        w13.contiguous(),
        w2.contiguous(),
        top_k,
        route_scale,
        route_norm,
        score_func,
        num_heads,
        num_experts,
        w13_scale.contiguous() if fp8 else None,
        w2_scale.contiguous() if fp8 else None,
    )
    if tokens.size(0) <= chunk:
        return _routed_chunk(tokens, *args)
    out = torch.empty_like(tokens)
    for part, dst in zip(tokens.split(chunk), out.split(chunk)):
        dst.copy_(_routed_chunk(part, *args))
    return out


@triton.jit
def _sink_scale_inplace_kernel(
    out_ptr,
    lse_ptr,
    sinks_ptr,
    used,
    s_tot,
    H: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
):
    """Apply `out[:used] *= sigmoid(lse - sink)` and zero `out[used:s_tot]` in-place without FP32 buffer allocation."""
    h = tl.program_id(1)
    t = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    tmask = t < s_tot
    d = tl.arange(0, D)
    sink = tl.load(sinks_ptr + h).to(tl.float32)
    lse_v = tl.load(lse_ptr + h.to(tl.int64) * used + t, mask=t < used, other=0.0).to(tl.float32)
    sc = tl.where(t < used, tl.sigmoid(lse_v - sink), 0.0)
    ptr = out_ptr + (t[:, None] * H + h) * D + d[None, :]
    # Only valid attention rows were initialized. Multiplying a stale NaN by zero still yields NaN.
    val = tl.load(ptr, mask=(t < used)[:, None], other=0.0).to(tl.float32)
    tl.store(ptr, (val * sc[:, None]).to(out_ptr.dtype.element_ty), mask=tmask[:, None])


def flash_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks_local: torch.Tensor | None,
    used_tokens: int,
    softmax_scale: float,
) -> torch.Tensor:
    total_tokens, num_heads, head_dim = q.shape
    used = used_tokens if 0 < used_tokens <= total_tokens else total_tokens
    if not used:
        return torch.zeros_like(q)

    if _mate_fa_func is not None:
        out_buf = q.new_empty(total_tokens, num_heads, head_dim)
        out_raw, lse = _mate_fa_func(
            q[None, :used],
            k[None, :used],
            v[None, :used],
            max_seqlen_q=used,
            max_seqlen_k=used,
            softmax_scale=softmax_scale,
            causal=False,
            return_softmax_lse=True,
            out=out_buf[None, :used],
        )
        if out_raw.data_ptr() != out_buf.data_ptr():
            out_buf[:used].copy_(out_raw[0])
    else:
        from lightx2v.models.networks.magi2.kernels import _run_fa_with_sinks

        return _run_fa_with_sinks(q, k, v, sinks_local, used_tokens, softmax_scale)

    if sinks_local is not None and (head_dim & (head_dim - 1)) == 0:
        _sink_scale_inplace_kernel[(triton.cdiv(total_tokens, 16), num_heads)](
            out_buf,
            lse[0].contiguous(),
            sinks_local.float().contiguous(),
            used,
            total_tokens,
            H=num_heads,
            D=head_dim,
            BT=16,
            num_warps=4,
        )
    else:
        if sinks_local is not None:
            lse_t = lse[0].transpose(0, 1)
            scale = torch.sigmoid(lse_t.float() - sinks_local.float().unsqueeze(0)).unsqueeze(-1)
            out_buf[:used] = (out_buf[:used].float() * scale).to(q.dtype)
        if used < total_tokens:
            out_buf[used:].zero_()
    return out_buf


# Match the shared torch.library schemas at registration.
magi2_swiglu7_interleaved_op = swiglu7_interleaved


def prepare_router_gate(gate_fp32: torch.Tensor) -> torch.Tensor:
    return gate_fp32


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
) -> torch.Tensor:
    if activation_qmax is not None:
        raise ValueError("MAGI-2 on MUSA requires full-range per-token FP8 activations")
    return routed_moe(tokens, gate_fp32, expert_bias, w13, w2, top_k, route_scale, route_norm, score_func, num_heads, num_experts, w13_scale, w2_scale)
