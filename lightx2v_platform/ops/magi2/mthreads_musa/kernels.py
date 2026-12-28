# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 BF16 and blockwise FP8 operations for Moore Threads MUSA."""

from __future__ import annotations

import os
from collections.abc import Sequence
from functools import partial

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

try:
    from mate import flash_attn_varlen_func as _mate_fa_func
except ImportError:
    _mate_fa_func = None

try:
    from mate import sage_attn_quantized as _mate_sage_attn_quantized
except ImportError:
    _mate_sage_attn_quantized = None

try:
    from mate.gemm import ragged_m_moe_gemm_16bit as _mate_ragged_moe_gemm_16bit
except ImportError:
    _mate_ragged_moe_gemm_16bit = None

try:
    from mate.gemm import ragged_m_moe_gemm_8bit as _mate_ragged_moe_gemm_8bit
except ImportError:
    _mate_ragged_moe_gemm_8bit = None

try:
    from mate.deep_gemm import fp8_gemm_nt as _mate_fp8_gemm_nt
except ImportError:
    _mate_fp8_gemm_nt = None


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


_FP8_E4M3_MAX = 448.0


@triton.jit
def _quant_act_fp8_1x128_kernel(x_ptr, q_ptr, s_ptr, M, K: tl.constexpr, BLOCK_M: tl.constexpr):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_g = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_g * 128 + tl.arange(0, 128)
    mask_m = offs_m < M
    x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-12)
    scale = amax / 448.0
    q = tl.clamp(x / scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
    tl.store(q_ptr + offs_m[:, None] * K + offs_k[None, :], q, mask=mask_m[:, None])
    tl.store(s_ptr + offs_m * (K // 128) + pid_g, scale, mask=mask_m)


@triton.jit
def _swiglu7_fp8_1x128_kernel(x_ptr, q_ptr, s_ptr, M, INTER: tl.constexpr, alpha, limit, BLOCK_M: tl.constexpr):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_g = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    offs_256 = pid_g * 256 + tl.arange(0, 256)
    raw = tl.load(x_ptr + offs_m[:, None] * (2 * INTER) + offs_256[None, :], mask=mask_m[:, None], other=0.0)
    g, u = tl.split(tl.reshape(raw, (BLOCK_M, 128, 2)))
    g = tl.minimum(g.to(tl.float32), limit)
    u = tl.minimum(tl.maximum(u.to(tl.float32), -limit), limit)
    val = g * tl.sigmoid(alpha * g) * (u + 1.0)
    amax = tl.maximum(tl.max(tl.abs(val), axis=1), 1e-12)
    scale = amax / 448.0
    q = tl.clamp(val / scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
    offs_128 = pid_g * 128 + tl.arange(0, 128)
    tl.store(q_ptr + offs_m[:, None] * INTER + offs_128[None, :], q, mask=mask_m[:, None])
    tl.store(s_ptr + offs_m * (INTER // 128) + pid_g, scale, mask=mask_m)


def quant_act_fp8_1x128(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic 1x128 per-group E4M3 activation quantization for 2D [M, K] tensors."""
    if not x.is_contiguous():
        x = x.contiguous()
    m, k = x.shape
    if k % 128 != 0:
        raise ValueError(f"1x128 FP8 quantization requires K divisible by 128, got K={k}")
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty((m, k // 128), dtype=torch.float32, device=x.device)
    if m == 0:
        return q, s
    if x.device.type != "cpu":
        bm = 16
        _quant_act_fp8_1x128_kernel[(triton.cdiv(m, bm), k // 128)](x, q, s, m, K=k, BLOCK_M=bm, num_warps=4)
        return q, s
    xv = x.float().view(m, k // 128, 128)
    scale = (xv.abs().amax(dim=-1).clamp(min=1e-12) / _FP8_E4M3_MAX).to(torch.float32)
    q = (xv / scale.unsqueeze(-1)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn).view(m, k)
    return q.contiguous(), scale.contiguous()


def swiglu7_fp8_1x128(gu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused interleaved SwiGLU7 + 1x128 E4M3 quantization for 2D [M, 2*INTER] tensors."""
    from lightx2v.models.networks.magi2.kernels import SWIGLU7_ALPHA, SWIGLU7_LIMIT

    if not gu.is_contiguous():
        gu = gu.contiguous()
    m, two_inter = gu.shape
    inter = two_inter // 2
    if two_inter % 256 != 0:
        raise ValueError(f"SwiGLU7 FP8 quantization requires width divisible by 256, got {two_inter}")
    q = torch.empty((m, inter), dtype=torch.float8_e4m3fn, device=gu.device)
    s = torch.empty((m, inter // 128), dtype=torch.float32, device=gu.device)
    if m == 0:
        return q, s
    if gu.device.type != "cpu":
        bm = 16
        _swiglu7_fp8_1x128_kernel[(triton.cdiv(m, bm), inter // 128)](
            gu,
            q,
            s,
            m,
            INTER=inter,
            alpha=SWIGLU7_ALPHA,
            limit=SWIGLU7_LIMIT,
            BLOCK_M=bm,
            num_warps=4,
        )
        return q, s
    return quant_act_fp8_1x128(swiglu7_interleaved(gu))


def quantize_weight_fp8_128x128(w: torch.Tensor, *, expert_chunk: int = 128, row_chunk: int = 4096) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric 128x128 blockwise E4M3 quantization for 2D [N, K] or 3D [E, N, K] weights."""
    if w.ndim not in (2, 3):
        raise ValueError(f"128x128 FP8 weight quantization expects 2D or 3D tensor, got shape {tuple(w.shape)}")
    n, k = w.shape[-2], w.shape[-1]
    if n % 128 != 0 or k % 128 != 0:
        raise ValueError(f"128x128 FP8 weight quantization requires N, K divisible by 128, got {tuple(w.shape)}")
    # Quantize chunks of experts or output rows to bound peak FP32 scratch space.
    if w.ndim == 2 and row_chunk % 128:
        raise ValueError("FP8 row chunks must be aligned to 128 rows")
    chunk = expert_chunk if w.ndim == 3 else row_chunk
    if w.shape[0] > chunk:
        q = torch.empty(w.shape, dtype=torch.float8_e4m3fn, device=w.device)
        scales = torch.empty((*w.shape[:-2], n // 128, k // 128), dtype=torch.float32, device=w.device)
        scale_chunk = chunk if w.ndim == 3 else chunk // 128
        for part, q_out, scale_out in zip(w.split(chunk), q.split(chunk), scales.split(scale_chunk)):
            q_part, scale = _quantize_blocks(part)
            q_out.copy_(q_part)
            scale_out.copy_(scale)
            del q_part, scale
        return q, scales
    return _quantize_blocks(w)


def _quantize_blocks(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n, k = w.shape[-2:]
    wb = w.float().view(*w.shape[:-2], n // 128, 128, k // 128, 128)
    amax = wb.abs().amax(dim=(-3, -1)).clamp(min=1e-12)
    scale = (amax / _FP8_E4M3_MAX).to(torch.float32)
    q = (wb / scale.unsqueeze(-2).unsqueeze(-1)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn).view(*w.shape)
    return q.contiguous(), scale.contiguous()


def _fp8_mate_gemm_prequant(
    xq: torch.Tensor,
    xs: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    out_dtype: torch.dtype,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if _mate_fp8_gemm_nt is None:
        raise RuntimeError("fp8-mate linear requires mate.deep_gemm.fp8_gemm_nt")
    m = xq.shape[0]
    n = weight.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=out_dtype, device=xq.device)
    if m == 0:
        return out
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    s_c = scale if scale.is_contiguous() else scale.contiguous()
    _mate_fp8_gemm_nt((xq, xs), (w_c, s_c), out, recipe=(1, 128, 128))
    return out


def fp8_mate_linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Blockwise W8A8 FP8 linear (1x128 act, 128x128 weight) via MATE DeepGEMM."""
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    if x2d.shape[0] == 0:
        return x.new_empty((*orig_shape[:-1], weight.shape[0]))
    xq, xs = quant_act_fp8_1x128(x2d)
    out = _fp8_mate_gemm_prequant(xq, xs, weight, scale, x.dtype)
    return out.view(*orig_shape[:-1], weight.shape[0])


def _modality_fp8_blockwise_gemm_prequant(
    xq: torch.Tensor,
    xs: torch.Tensor,
    weights: Sequence[torch.Tensor],
    scales: Sequence[torch.Tensor],
    modality_ids: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    from lightx2v.models.networks.magi2.kernels import cached_modality_runs

    runs = cached_modality_runs(modality_ids)
    if len(runs) == 1:
        m = runs[0][2]
        return _fp8_mate_gemm_prequant(xq, xs, weights[m], scales[m], out_dtype)
    out = torch.empty((xq.shape[0], weights[0].shape[0]), dtype=out_dtype, device=xq.device)
    for start, count, m in runs:
        end = start + count
        _fp8_mate_gemm_prequant(xq[start:end], xs[start:end], weights[m], scales[m], out_dtype, out=out[start:end])
    return out


@torch.library.custom_op("lightx2v::magi2_modality_fp8_blockwise_linear", mutates_args=())
def magi2_modality_fp8_blockwise_linear_op(
    x: torch.Tensor,
    weights: Sequence[torch.Tensor],
    scales: Sequence[torch.Tensor],
    modality_ids: torch.Tensor,
) -> torch.Tensor:
    if x.shape[0] == 0:
        return x.new_empty((0, weights[0].shape[0]))
    xq, xs = quant_act_fp8_1x128(x)
    return _modality_fp8_blockwise_gemm_prequant(xq, xs, weights, scales, modality_ids, x.dtype)


@magi2_modality_fp8_blockwise_linear_op.register_fake
def _magi2_modality_fp8_blockwise_linear_fake(
    x: torch.Tensor,
    weights: Sequence[torch.Tensor],
    scales: Sequence[torch.Tensor],
    modality_ids: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weights[0].shape[0]))


def merge_fp8(x, weight, scale, activation_qmax):
    return fp8_mate_linear(x, weight, scale)


def _shared_fp8_mlp(x, w1, s1, w2, s2, activation_qmax):
    q, scale = swiglu7_fp8_1x128(fp8_mate_linear(x, w1, s1))
    return _fp8_mate_gemm_prequant(q, scale, w2, s2, x.dtype)


def _modality_shared_fp8_mlp(x, w1, s1, w2, s2, modality_ids, activation_qmax, fc1, xq):
    q, scale = swiglu7_fp8_1x128(magi2_modality_fp8_blockwise_linear_op(x, w1, s1, modality_ids))
    return _modality_fp8_blockwise_gemm_prequant(q, scale, w2, s2, modality_ids, x.dtype)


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


def _grouped_gemm(a, weight, weight_scale, counts, out):
    if weight_scale is None:
        _mate_ragged_moe_gemm_16bit(a, weight, counts, out, gemm_mode="per_expert", major_a_mode="K", major_b_mode="K")
    else:
        _mate_ragged_moe_gemm_8bit(
            a,
            (weight, weight_scale),
            counts,
            out=out,
            gemm_mode="per_expert",
            major_a_mode="K",
            major_b_mode="K",
            scale_granularity_mnk=(1, 128, 128),
        )


def _routed_chunk(tokens, gate, expert_bias, w13, w2, top_k, route_scale, route_norm, score_func, num_heads, num_experts, w13_scale, w2_scale):
    num_tokens, _, head_dim = tokens.shape
    dev = tokens.device
    total_experts = num_heads * num_experts

    from lightx2v.models.networks.magi2.kernels import ROUTE_NORM_EPS

    # Exact FP32 routing matching BF16 reference.
    per_head = tokens.float().transpose(0, 1)  # [H, N, D]
    gate_t = gate.view(num_heads, num_experts, head_dim).transpose(1, 2).float()
    logits = torch.bmm(per_head, gate_t)  # [H, N, E]
    scores = F.softmax(logits, dim=-1) if score_func == "softmax" else logits.sigmoid()
    biased = scores + expert_bias.view(num_heads, 1, num_experts)
    topk_ids = torch.topk(biased, k=top_k, dim=-1, sorted=False)[1]  # [H, N, K]
    topk_weights = scores.gather(-1, topk_ids)
    if route_norm and top_k > 1:
        topk_weights = F.normalize(topk_weights, p=1, dim=-1, eps=ROUTE_NORM_EPS)
    topk_weights = (topk_weights * route_scale).contiguous()

    id_dtype = torch.int16 if total_experts <= 32767 else torch.int32
    head_offsets = (torch.arange(num_heads, device=dev, dtype=id_dtype) * num_experts).view(num_heads, 1, 1)
    global_ids = (topk_ids.to(id_dtype) + head_offsets).reshape(-1)
    order = torch.argsort(global_ids)
    sorted_ids = global_ids.index_select(0, order).to(torch.int32)
    counts = torch.bincount(sorted_ids, minlength=total_experts).to(torch.int32)

    per_head_bf16 = tokens.transpose(0, 1).contiguous().view(num_heads * num_tokens, head_dim).bfloat16()
    tok_idx = torch.div(order, top_k, rounding_mode="floor")
    a = per_head_bf16.index_select(0, tok_idx).contiguous()
    del per_head_bf16, tok_idx, sorted_ids, global_ids

    total_rows = a.shape[0]
    fp8 = w13_scale is not None
    if fp8:
        a = quant_act_fp8_1x128(a)
    gu = torch.empty((total_rows, w13.shape[1]), dtype=torch.bfloat16, device=dev)
    _grouped_gemm(a, w13, w13_scale, counts, gu)
    del a
    act = swiglu7_fp8_1x128(gu) if fp8 else swiglu7_interleaved(gu)
    del gu
    y = torch.empty((total_rows, head_dim), dtype=torch.bfloat16, device=dev)
    _grouped_gemm(act, w2, w2_scale, counts, y)
    del act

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
    if fp8:
        if _mate_ragged_moe_gemm_8bit is None:
            raise RuntimeError("MAGI-2 blockwise FP8 experts require mate.gemm.ragged_m_moe_gemm_8bit")
        for w, scale in ((w13, w13_scale), (w2, w2_scale)):
            if w.dtype != torch.float8_e4m3fn or scale is None or scale.shape != (w.shape[0], w.shape[1] // 128, w.shape[2] // 128):
                raise ValueError("MAGI-2 MATE FP8 experts require 128x128 block scales")
    elif w13.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        raise ValueError("MAGI-2 on MUSA supports BF16 and blockwise FP8 experts")
    elif _mate_ragged_moe_gemm_16bit is None or os.environ.get("MAGI2_MOE_MATE", "1") == "0":
        from lightx2v.models.networks.magi2.kernels import _mh_moe_torch_fallback

        chunk = max(1, int(os.environ.get("MAGI2_MOE_FALLBACK_CHUNK_TOKENS", "32768")))
        if tokens.size(0) <= chunk:
            return _mh_moe_torch_fallback(tokens, *args)
        return torch.cat([_mh_moe_torch_fallback(part, *args) for part in tokens.split(chunk)])

    # Simultaneously live per expert row: BF16 gate/up and FP8 or BF16 activation.
    max_h_bytes = int(float(os.environ.get("MAGI2_MOE_MAX_H_GB", "1.6")) * (1024**3))
    bytes_per_token = num_heads * top_k * (w13.shape[1] // 2) * (5 if fp8 else 6)
    chunk = max(1024, max_h_bytes // bytes_per_token)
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


@triton.jit
def _quant_attn_seq128_fp8_kernel(x_ptr, q_ptr, s_ptr, used, H: tl.constexpr, D: tl.constexpr):
    """Per-128-token block E4M3 quantization for [used, H, D] attention Q/K tensors."""
    pid_b = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    offs_t = pid_b * 128 + tl.arange(0, 128)
    mask_t = offs_t < used
    offs_d = tl.arange(0, D)
    ptrs = x_ptr + (offs_t[:, None] * H + pid_h) * D + offs_d[None, :]
    x = tl.load(ptrs, mask=mask_t[:, None], other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x)), 1e-12)
    scale = amax / 448.0
    q = tl.clamp(x / scale, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(q_ptr + (offs_t[:, None] * H + pid_h) * D + offs_d[None, :], q, mask=mask_t[:, None])
    tl.store(s_ptr + pid_b * H + pid_h, scale)


@triton.jit
def _quant_attn_per_ch_fp8_kernel(x_ptr, s_ptr, q_ptr, used, H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr):
    """Per-channel E4M3 quantization for [used, H, D] attention V tensors using precomputed scales [H, D]."""
    pid_b = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    offs_t = pid_b * BT + tl.arange(0, BT)
    mask_t = offs_t < used
    offs_d = tl.arange(0, D)
    scale = tl.load(s_ptr + pid_h * D + offs_d).to(tl.float32)
    ptrs = x_ptr + (offs_t[:, None] * H + pid_h) * D + offs_d[None, :]
    x = tl.load(ptrs, mask=mask_t[:, None], other=0.0).to(tl.float32)
    q = tl.clamp(x / scale[None, :], -448.0, 448.0).to(tl.float8e4nv)
    tl.store(q_ptr + (offs_t[:, None] * H + pid_h) * D + offs_d[None, :], q, mask=mask_t[:, None])


def _quant_attn_seq128_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if not x.is_contiguous():
        x = x.contiguous()
    used, h, d = x.shape
    nb = (used + 127) // 128
    qx = torch.empty((used, h, d), dtype=torch.float8_e4m3fn, device=x.device)
    sx = torch.empty((nb, h, 1), dtype=torch.float32, device=x.device)
    _quant_attn_seq128_fp8_kernel[(nb, h)](x, qx, sx, used, H=h, D=d, num_warps=4)
    return qx, sx


def _quant_attn_per_ch_fp8(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if not v.is_contiguous():
        v = v.contiguous()
    used, h, d = v.shape
    sv = (v.abs().amax(dim=0).float().clamp_min(1e-12) / _FP8_E4M3_MAX).contiguous()
    qv = torch.empty((used, h, d), dtype=torch.float8_e4m3fn, device=v.device)
    bt = 64
    _quant_attn_per_ch_fp8_kernel[(triton.cdiv(used, bt), h)](v, sv, qv, used, H=h, D=d, BT=bt, num_warps=4)
    return qv, sv.view(1, h, d)


def _fp8_attention(q, k, v, softmax_scale):
    if _mate_sage_attn_quantized is None:
        raise RuntimeError("MAGI-2 mate_fp8 requires mate.sage_attn_quantized")
    qf, qs = _quant_attn_seq128_fp8(q)
    kf, ks = _quant_attn_seq128_fp8(k)
    vf, vs = _quant_attn_per_ch_fp8(v)
    return _mate_sage_attn_quantized(
        qf.unsqueeze(0),
        kf.unsqueeze(0),
        vf.unsqueeze(0),
        qs.unsqueeze(0),
        ks.unsqueeze(0),
        vs.unsqueeze(0),
        softmax_scale=softmax_scale,
        causal=False,
        quant_recipe=(128, 128, -1, 1),
        return_lse=True,
        backend="mubin",
    )


def attention_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks_local: torch.Tensor | None,
    used_tokens: int,
    softmax_scale: float,
    *,
    fp8: bool,
) -> torch.Tensor:
    total_tokens, num_heads, head_dim = q.shape
    used = used_tokens if 0 < used_tokens <= total_tokens else total_tokens
    if not used:
        return torch.zeros_like(q)

    if fp8:
        if head_dim & (head_dim - 1):
            raise ValueError("MAGI-2 mate_fp8 requires a power-of-two head dimension")
        out_raw, lse = _fp8_attention(q[:used], k[:used], v[:used], softmax_scale)
        if used == total_tokens:
            out_buf = out_raw[0].contiguous()
        else:
            out_buf = q.new_empty(total_tokens, num_heads, head_dim)
            out_buf[:used].copy_(out_raw[0])
        del out_raw
    elif _mate_fa_func is not None:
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


# Match the shared torch.library schemas at registration. MATE routes in FP32.
magi2_swiglu7_interleaved_op = swiglu7_interleaved
modality_fp8_linear = magi2_modality_fp8_blockwise_linear_op
flash_with_sinks = partial(attention_with_sinks, fp8=False)
extra_attention = {"mate_fp8": partial(attention_with_sinks, fp8=True)}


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
    return routed_moe(tokens, gate_fp32, expert_bias, w13, w2, top_k, route_scale, route_norm, score_func, num_heads, num_experts, w13_scale, w2_scale)
