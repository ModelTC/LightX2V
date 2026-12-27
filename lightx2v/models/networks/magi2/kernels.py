"""MAGI-2 custom ops and device-independent SP/EP scheduling."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.weak import WeakTensorKeyDictionary

from lightx2v_platform.ops.magi2 import ROUTE_NORM_EPS, SWIGLU7_ALPHA, SWIGLU7_LIMIT, clear_buffers, get_backend, staging_buffer

from . import torch_attention

_PG_REGISTRY: dict[int, dist.ProcessGroup] = {}
_PG_TO_KEY: dict[int, int] = {}
_MODALITY_RUNS_CACHE = WeakTensorKeyDictionary()
_W_PHI_PAD_CACHE = WeakTensorKeyDictionary()
_QKV_G_FUSED_CACHE = WeakTensorKeyDictionary()


def register_process_group(group: dist.ProcessGroup | None) -> int:
    """Register a ProcessGroup and return a stable integer key for custom_op args."""
    if group is None:
        return 0
    obj_id = id(group)
    if obj_id in _PG_TO_KEY:
        return _PG_TO_KEY[obj_id]
    key = len(_PG_REGISTRY) + 1
    _PG_REGISTRY[key] = group
    _PG_TO_KEY[obj_id] = key
    return key


def _get_process_group(key: int) -> dist.ProcessGroup | None:
    if key <= 0:
        return None
    return _PG_REGISTRY[key]


def cached_modality_runs(modality_ids: torch.Tensor) -> tuple[tuple[int, int, int], ...]:
    """Return cached `(start, count, modality_id)` contiguous segments for `modality_ids`."""
    runs = _MODALITY_RUNS_CACHE.get(modality_ids)
    if runs is not None:
        return runs
    changes = (modality_ids[1:] != modality_ids[:-1]).nonzero().flatten() + 1
    edges = [0, *changes.tolist(), int(modality_ids.numel())]
    runs = tuple((start, end - start, int(modality_ids[start])) for start, end in zip(edges, edges[1:]) if end > start)
    _MODALITY_RUNS_CACHE[modality_ids] = runs
    return runs


def clear_magi2_runtime_caches() -> None:
    """Release cached staging buffers, fused weight copies, and tensor metadata caches."""
    clear_buffers()
    _QKV_G_FUSED_CACHE.clear()
    _W_PHI_PAD_CACHE.clear()
    _MODALITY_RUNS_CACHE.clear()


def _swiglu7_torch(x):
    gate = x[..., ::2].float().clamp(max=SWIGLU7_LIMIT)
    up = x[..., 1::2].float().clamp(-SWIGLU7_LIMIT, SWIGLU7_LIMIT)
    return (gate * torch.sigmoid(SWIGLU7_ALPHA * gate) * (up + 1.0)).to(x.dtype)


@torch.library.custom_op("lightx2v::magi2_swiglu7_interleaved", mutates_args=())
def magi2_swiglu7_interleaved_op(x: torch.Tensor) -> torch.Tensor:
    backend = get_backend(x)
    if backend is not None and x.numel():
        return backend.swiglu7(x)
    return _swiglu7_torch(x)


@magi2_swiglu7_interleaved_op.register_fake
def _magi2_swiglu7_interleaved_fake(x: torch.Tensor) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], x.shape[-1] // 2))


swiglu7_interleaved = magi2_swiglu7_interleaved_op


@torch.library.custom_op("lightx2v::magi2_modality_linear", mutates_args=())
def magi2_modality_linear_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    modality_ids: torch.Tensor,
    num_modality: int,
    out_features: int,
) -> torch.Tensor:
    x = x.to(weight.dtype)
    if num_modality == 1:
        return F.linear(x, weight)
    weight_3d = weight.view(num_modality, out_features, weight.shape[1])
    if modality_ids.numel() == 1:
        return F.linear(x, weight_3d[int(modality_ids[0])])
    out = x.new_empty((*x.shape[:-1], out_features))
    for start, count, modality in cached_modality_runs(modality_ids):
        out[start : start + count] = F.linear(x.narrow(0, start, count), weight_3d[modality])
    return out


@magi2_modality_linear_op.register_fake
def _magi2_modality_linear_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    modality_ids: torch.Tensor,
    num_modality: int,
    out_features: int,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], out_features), dtype=weight.dtype)


def _mh_moe_torch_fallback(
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
) -> torch.Tensor:
    num_tokens, _, head_dim = tokens.shape
    per_head = tokens.float().transpose(0, 1)
    gate_t = gate.view(num_heads, num_experts, head_dim).transpose(1, 2).float()
    logits = torch.bmm(per_head, gate_t)
    scores = F.softmax(logits, dim=-1) if score_func == "softmax" else logits.sigmoid()
    biased = scores + expert_bias.view(num_heads, 1, num_experts)
    topk_ids = torch.topk(biased, k=top_k, dim=-1, sorted=False)[1]
    topk_weights = scores.gather(-1, topk_ids)
    if route_norm and top_k > 1:
        topk_weights = F.normalize(topk_weights, p=1, dim=-1, eps=ROUTE_NORM_EPS)
    topk_weights = topk_weights * route_scale

    out = torch.zeros((num_heads, num_tokens, head_dim), dtype=torch.float32, device=tokens.device)
    for h in range(num_heads):
        h_tok = tokens[:, h, :]
        h_ids = topk_ids[h]
        h_w = topk_weights[h]
        w13_h = w13[h * num_experts : (h + 1) * num_experts]
        w2_h = w2[h * num_experts : (h + 1) * num_experts]
        flat_ids = h_ids.reshape(-1)
        order = torch.argsort(flat_ids, stable=True)
        sorted_ids = flat_ids[order]
        counts = torch.bincount(sorted_ids, minlength=num_experts).tolist()
        tok_idx = order // top_k
        gathered = h_tok.index_select(0, tok_idx).bfloat16()
        splits = torch.split(gathered, counts, dim=0)
        res_chunks = []
        for e_idx, chunk in enumerate(splits):
            if chunk.shape[0] == 0:
                res_chunks.append(chunk)
                continue
            act = _swiglu7_torch(F.linear(chunk, w13_h[e_idx].bfloat16()))
            res_chunks.append(F.linear(act, w2_h[e_idx].bfloat16()))
        y_sorted = torch.cat(res_chunks, dim=0)
        y_orig = torch.empty_like(y_sorted)
        y_orig[order] = y_sorted
        y_orig = y_orig.view(num_tokens, top_k, head_dim).float() * h_w.unsqueeze(-1)
        out[h] = y_orig.sum(dim=1)
    return out.transpose(0, 1).to(tokens.dtype)


@torch.library.custom_op("lightx2v::magi2_ep_moe_overlapped", mutates_args=())
def magi2_ep_moe_overlapped_op(
    h_norm: torch.Tensor,
    moe_in: torch.Tensor,
    modality_ids: torch.Tensor,
    gate_fp32: torch.Tensor,
    expert_bias: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    merge_weight: torch.Tensor,
    shared_fc1_weight: torch.Tensor,
    shared_fc2_weight: torch.Tensor,
    mod_fc1_weight: torch.Tensor,
    mod_fc2_weight: torch.Tensor,
    num_heads: int,
    local_num_heads: int,
    num_experts: int,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    score_func: str,
    num_modality: int,
    modality_inter: int,
    ep_group_key: int,
    overlap_ep: bool,
) -> torch.Tensor:
    ep_group = _get_process_group(ep_group_key)
    ep_size = 1 if ep_group is None else dist.get_world_size(ep_group)
    num_tokens, hidden_size = h_norm.shape
    moe_hidden = moe_in.shape[1]
    head_dim = moe_hidden // num_heads

    if ep_size > 1:
        shape = (ep_size, num_tokens, local_num_heads, head_dim)
        send = staging_buffer(("ep_send", ep_group_key), shape, moe_in.dtype, moe_in.device)
        recv = staging_buffer(("ep_recv", ep_group_key), shape, moe_in.dtype, moe_in.device)
        send.copy_(moe_in.view(num_tokens, ep_size, local_num_heads, head_dim).transpose(0, 1))
        dispatch = dist.all_to_all_single(recv, send, group=ep_group, async_op=overlap_ep)
        owned = recv.view(-1, local_num_heads, head_dim)
    else:
        owned = moe_in.view(num_tokens, local_num_heads, head_dim)

    # The two shared experts overlap dispatch and the return transfer, respectively.
    agnostic = F.linear(swiglu7_interleaved(F.linear(h_norm.to(shared_fc1_weight.dtype), shared_fc1_weight)), shared_fc2_weight)
    if ep_size > 1 and overlap_ep:
        dispatch.wait()

    backend = get_backend(owned)
    args = (owned, gate_fp32, expert_bias, w13, w2, top_k, route_scale, route_norm, score_func)
    moe_out = backend.ranked_moe(*args) if backend is not None else None
    if moe_out is None:
        moe_out = _mh_moe_torch_fallback(*args, local_num_heads, num_experts)

    if ep_size > 1:
        returned = staging_buffer(("ep_urecv", ep_group_key), shape, moe_out.dtype, moe_out.device)
        combine = dist.all_to_all_single(returned, moe_out.contiguous().view(shape), group=ep_group, async_op=overlap_ep)
    per_mod = magi2_modality_linear_op(
        swiglu7_interleaved(magi2_modality_linear_op(h_norm, mod_fc1_weight, modality_ids, num_modality, 2 * modality_inter)),
        mod_fc2_weight,
        modality_ids,
        num_modality,
        hidden_size,
    )
    if ep_size > 1:
        if overlap_ep:
            combine.wait()
        moe_out = returned.transpose(0, 1)
    routed = F.linear(moe_out.reshape(num_tokens, moe_hidden).to(merge_weight.dtype), merge_weight)
    return routed + agnostic + per_mod


@magi2_ep_moe_overlapped_op.register_fake
def _magi2_ep_moe_overlapped_fake(
    h_norm: torch.Tensor,
    moe_in: torch.Tensor,
    modality_ids: torch.Tensor,
    gate_fp32: torch.Tensor,
    expert_bias: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    merge_weight: torch.Tensor,
    shared_fc1_weight: torch.Tensor,
    shared_fc2_weight: torch.Tensor,
    mod_fc1_weight: torch.Tensor,
    mod_fc2_weight: torch.Tensor,
    num_heads: int,
    local_num_heads: int,
    num_experts: int,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    score_func: str,
    num_modality: int,
    modality_inter: int,
    ep_group_key: int,
    overlap_ep: bool,
) -> torch.Tensor:
    return torch.empty_like(h_norm)


def _get_mhc_w_phi_pad(norm_weight: torch.Tensor, phi_fused: torch.Tensor, num_modality: int) -> torch.Tensor:
    k_dim, n_cols = phi_fused.shape
    key = (
        norm_weight.data_ptr(),
        getattr(norm_weight, "_version", 0),
        phi_fused.data_ptr(),
        getattr(phi_fused, "_version", 0),
        num_modality,
        phi_fused.device,
    )
    cached = _W_PHI_PAD_CACHE.get(phi_fused)
    if cached is not None and cached[0] == key:
        return cached[1]
    w_pad = torch.zeros((num_modality, k_dim, 32), dtype=torch.bfloat16, device=phi_fused.device)
    nw = norm_weight.float().view(num_modality, k_dim)
    phi_f = phi_fused.float()
    w_pad[:, :, :n_cols].copy_((nw.unsqueeze(-1) * phi_f.unsqueeze(0)).bfloat16())
    _W_PHI_PAD_CACHE[phi_fused] = (key, w_pad)
    return w_pad


@torch.library.custom_op("lightx2v::magi2_mhc_pre_norm_fused", mutates_args=())
def magi2_mhc_pre_norm_fused_op(
    streams: torch.Tensor,
    mhc_norm_weight: torch.Tensor,
    phi_fused: torch.Tensor,
    alpha_pre: torch.Tensor,
    bias_pre: torch.Tensor,
    matmul_scale: float,
    mhc_eps: float,
    out_norm_weight: torch.Tensor,
    out_norm_eps: float,
    modality_ids: torch.Tensor,
    mhc_num_modality: int,
    out_num_modality: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens, num_stream, hidden = streams.shape
    k_dim = num_stream * hidden
    w_phi_pad = _get_mhc_w_phi_pad(mhc_norm_weight, phi_fused, mhc_num_modality)
    runs = ((0, tokens, 0),) if mhc_num_modality == 1 else cached_modality_runs(modality_ids)
    backend = get_backend(streams)
    if backend is not None:
        result = backend.mhc_pre_norm(streams, w_phi_pad, alpha_pre, bias_pre, matmul_scale, mhc_eps, out_norm_weight, out_norm_eps, modality_ids, runs, out_num_modality)
        if result is not None:
            return result

    flat = streams.reshape(tokens, k_dim).float()
    rms = flat * torch.rsqrt(flat.pow(2).mean(-1, keepdim=True) + mhc_eps)
    n_cols = phi_fused.shape[1]
    w_f = w_phi_pad[:, :, :n_cols].float()
    if mhc_num_modality == 1:
        fused = torch.matmul(rms, w_f[0])
    else:
        fused = torch.empty((tokens, n_cols), dtype=torch.float32, device=streams.device)
        for start, count, mod in runs:
            fused[start : start + count] = torch.matmul(rms[start : start + count], w_f[mod])
    h_pre, h_post, h_res = torch.split(fused, [num_stream, num_stream, num_stream * num_stream], dim=-1)
    gate = torch.sigmoid(alpha_pre.float() * matmul_scale * h_pre + bias_pre.float())
    x_in = torch.einsum("tn,tnc->tc", gate.to(streams.dtype), streams)
    xf = x_in.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + out_norm_eps)
    if out_num_modality == 1:
        x_norm = (xf * out_norm_weight.float()).to(streams.dtype)
    else:
        w2 = out_norm_weight.float().view(out_num_modality, hidden).index_select(0, modality_ids)
        x_norm = (xf * w2).to(streams.dtype)
    # Custom op outputs cannot alias two views of the same projection.
    return x_norm, h_post.clone(), h_res.contiguous().view(tokens, num_stream, num_stream)


@magi2_mhc_pre_norm_fused_op.register_fake
def _magi2_mhc_pre_norm_fused_fake(
    streams: torch.Tensor,
    mhc_norm_weight: torch.Tensor,
    phi_fused: torch.Tensor,
    alpha_pre: torch.Tensor,
    bias_pre: torch.Tensor,
    matmul_scale: float,
    mhc_eps: float,
    out_norm_weight: torch.Tensor,
    out_norm_eps: float,
    modality_ids: torch.Tensor,
    mhc_num_modality: int,
    out_num_modality: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens, num_stream, hidden = streams.shape
    return (
        streams.new_empty((tokens, hidden)),
        streams.new_empty((tokens, num_stream), dtype=torch.float32),
        streams.new_empty((tokens, num_stream, num_stream), dtype=torch.float32),
    )


@torch.library.custom_op("lightx2v::magi2_mhc_sinkhorn_mix_output", mutates_args=())
def magi2_mhc_sinkhorn_mix_output_op(
    streams: torch.Tensor,
    block_out: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
    alpha_post: torch.Tensor,
    bias_post: torch.Tensor,
    alpha_res: torch.Tensor,
    bias_res: torch.Tensor,
    matmul_scale: float,
    sinkhorn_iters: int,
    eps: float,
) -> torch.Tensor:
    tokens, num_stream, hidden = streams.shape
    backend = get_backend(streams)
    if backend is not None:
        result = backend.mhc_mix_output(streams, block_out, h_post, h_res, alpha_post, bias_post, alpha_res, bias_res, matmul_scale, sinkhorn_iters, eps)
        if result is not None:
            return result
    post = 2.0 * torch.sigmoid(alpha_post * matmul_scale * h_post + bias_post)
    h = alpha_res * matmul_scale * h_res.float() + bias_res
    m = torch.exp(h - h.amax(dim=(-2, -1), keepdim=True))
    for _ in range(sinkhorn_iters):
        m = m / (m.sum(dim=-2, keepdim=True) + eps)
        m = m / (m.sum(dim=-1, keepdim=True) + eps)
    mixed = torch.bmm(m, streams.float())
    return mixed.addcmul_(post.unsqueeze(-1), block_out.float().unsqueeze(1)).to(streams.dtype)


@magi2_mhc_sinkhorn_mix_output_op.register_fake
def _magi2_mhc_sinkhorn_mix_output_fake(
    streams: torch.Tensor,
    block_out: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
    alpha_post: torch.Tensor,
    bias_post: torch.Tensor,
    alpha_res: torch.Tensor,
    bias_res: torch.Tensor,
    matmul_scale: float,
    sinkhorn_iters: int,
    eps: float,
) -> torch.Tensor:
    return torch.empty_like(streams)


@torch.library.custom_op("lightx2v::magi2_qkvg_linear", mutates_args=())
def magi2_qkvg_linear_op(
    x: torch.Tensor,
    qkv_weight: torch.Tensor,
    g_weight: torch.Tensor,
) -> torch.Tensor:
    key = (
        qkv_weight.data_ptr(),
        getattr(qkv_weight, "_version", 0),
        g_weight.data_ptr(),
        getattr(g_weight, "_version", 0),
        qkv_weight.device,
    )
    cached = _QKV_G_FUSED_CACHE.get(qkv_weight)
    if cached is not None and cached[0] == key:
        w_fused = cached[1]
    else:
        w_fused = torch.cat((qkv_weight, g_weight), dim=0).contiguous()
        _QKV_G_FUSED_CACHE[qkv_weight] = (key, w_fused)
    return F.linear(x.to(w_fused.dtype), w_fused)


@magi2_qkvg_linear_op.register_fake
def _magi2_qkvg_linear_fake(
    x: torch.Tensor,
    qkv_weight: torch.Tensor,
    g_weight: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], qkv_weight.shape[0] + g_weight.shape[0]), dtype=qkv_weight.dtype)


def _qknorm_rope_pack_torch_fallback(
    qkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope: torch.Tensor,
    modality_ids: torch.Tensor,
    num_modality: int,
    num_q: int,
    num_kv: int,
    head_dim: int,
    eps: float,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens = qkv.shape[0]
    q, k, v = qkv.split([num_q * head_dim, num_kv * head_dim, num_kv * head_dim], dim=-1)
    q = q.view(tokens, num_q, head_dim).float()
    k = k.view(tokens, num_kv, head_dim).float()
    v = v.view(tokens, num_kv, head_dim)

    def _norm(x, w):
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        if num_modality == 1:
            return x * w.float()
        w2 = w.float().view(num_modality, head_dim).index_select(0, modality_ids)
        return x * w2.unsqueeze(1)

    q = _norm(q, q_norm_w)
    k = _norm(k, k_norm_w)
    sin, cos = rope.tensor_split(2, -1)
    rotary_dim = cos.shape[-1] * 2
    cos2 = cos.repeat(1, 2).unsqueeze(1)
    sin2 = sin.repeat(1, 2).unsqueeze(1)

    def _rope(x):
        r, p = x[..., :rotary_dim], x[..., rotary_dim:]
        f, s = r.chunk(2, dim=-1)
        out = r * cos2 + torch.cat((-s, f), dim=-1) * sin2
        return (torch.cat((out, p), dim=-1) if p.numel() else out).to(out_dtype)

    return _rope(q), _rope(k), v.to(out_dtype)


def _fused_qknorm_rope_sp_prep(
    qkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope: torch.Tensor,
    modality_ids: torch.Tensor,
    num_modality: int,
    num_q: int,
    num_kv: int,
    head_dim: int,
    eps: float,
    sp_group: dist.ProcessGroup | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sp_size = 1 if sp_group is None else dist.get_world_size(sp_group)
    seq_local = qkv.shape[0]
    local_q, local_kv = num_q // sp_size, num_kv // sp_size
    shape = (sp_size, seq_local, local_q + 2 * local_kv, head_dim)
    backend = get_backend(qkv)
    if backend is not None or sp_size > 1:
        send = staging_buffer(("qkv_send", id(sp_group)), shape, qkv.dtype, qkv.device)
    packed = backend is not None and backend.pack_qkv(qkv, q_norm_w, k_norm_w, rope, modality_ids, num_modality, num_q, num_kv, head_dim, eps, send)
    if not packed:
        q, k, v = _qknorm_rope_pack_torch_fallback(qkv, q_norm_w, k_norm_w, rope, modality_ids, num_modality, num_q, num_kv, head_dim, eps, qkv.dtype)
        if sp_size == 1:
            return q, k, v
        for part, target in zip((q, k, v), send.split((local_q, local_kv, local_kv), dim=2)):
            target.copy_(part.view(seq_local, sp_size, -1, head_dim).transpose(0, 1))

    recv = send
    if sp_size > 1:
        recv = staging_buffer(("qkv_recv", id(sp_group)), shape, qkv.dtype, qkv.device)
        dist.all_to_all_single(recv, send, group=sp_group)
    if packed:
        return backend.unpack_qkv(recv, local_q, local_kv)
    return tuple(part.contiguous() for part in recv.flatten(0, 1).split((local_q, local_kv, local_kv), dim=1))


def _fused_sp_out_gate(
    out: torch.Tensor,
    gate: torch.Tensor,
    sp_group: dist.ProcessGroup | None,
) -> torch.Tensor:
    seq_full, local_h, head_dim = out.shape
    sp_size = 1 if sp_group is None else dist.get_world_size(sp_group)
    seq_local = seq_full // sp_size
    recv = out.view(sp_size, seq_local, local_h, head_dim).contiguous()
    if sp_size > 1:
        send = recv
        recv = staging_buffer(("o_recv", id(sp_group)), send.shape, out.dtype, out.device)
        dist.all_to_all_single(recv, send, group=sp_group)
    backend = get_backend(out)
    if backend is not None and head_dim == 128:
        return backend.out_gate(recv, gate)
    local = recv.transpose(0, 1).reshape(seq_local, sp_size * local_h, head_dim)
    return (local.float() * torch.sigmoid(gate.float()).unsqueeze(-1)).flatten(1).to(out.dtype)


@torch.library.custom_op("lightx2v::magi2_fa3_sink_attn_qkv", mutates_args=())
def magi2_fa3_sink_attn_qkv_op(
    qkv: torch.Tensor,
    gate: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope: torch.Tensor,
    modality_ids: torch.Tensor,
    sinks_local: torch.Tensor,
    used_tokens: int,
    num_modality: int,
    num_q: int,
    num_kv: int,
    head_dim: int,
    eps: float,
    softmax_scale: float,
    sp_group_key: int,
) -> torch.Tensor:
    sp_group = _get_process_group(sp_group_key)
    q, k, v = _fused_qknorm_rope_sp_prep(qkv, q_norm_w, k_norm_w, rope, modality_ids, num_modality, num_q, num_kv, head_dim, eps, sp_group)
    sinks_arg = sinks_local if sinks_local.numel() > 0 else None
    backend = get_backend(q)
    args = (q, k, v, sinks_arg, used_tokens, softmax_scale)
    out = backend.sink_attention(*args) if backend is not None else None
    if out is None:
        out = torch_attention.sink_attention(*args)
    return _fused_sp_out_gate(out, gate, sp_group)


@magi2_fa3_sink_attn_qkv_op.register_fake
def _magi2_fa3_sink_attn_qkv_fake(
    qkv: torch.Tensor,
    gate: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope: torch.Tensor,
    modality_ids: torch.Tensor,
    sinks_local: torch.Tensor,
    used_tokens: int,
    num_modality: int,
    num_q: int,
    num_kv: int,
    head_dim: int,
    eps: float,
    softmax_scale: float,
    sp_group_key: int,
) -> torch.Tensor:
    return qkv.new_empty((qkv.shape[0], num_q * head_dim))


@torch.library.custom_op("lightx2v::magi2_ffa_block_attn_qkv", mutates_args=())
def magi2_ffa_block_attn_qkv_op(
    qkv: torch.Tensor,
    gate: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope: torch.Tensor,
    modality_ids: torch.Tensor,
    q_ranges: torch.Tensor,
    k_ranges: torch.Tensor,
    num_modality: int,
    num_q: int,
    num_kv: int,
    head_dim: int,
    eps: float,
    softmax_scale: float,
    sp_group_key: int,
) -> torch.Tensor:
    sp_group = _get_process_group(sp_group_key)
    q, k, v = _fused_qknorm_rope_sp_prep(qkv, q_norm_w, k_norm_w, rope, modality_ids, num_modality, num_q, num_kv, head_dim, eps, sp_group)
    backend = get_backend(q)
    args = (q, k, v, q_ranges, k_ranges, softmax_scale)
    out = backend.block_attention(*args) if backend is not None else None
    if out is None:
        out = torch_attention.block_attention(*args)
    return _fused_sp_out_gate(out, gate, sp_group)


@magi2_ffa_block_attn_qkv_op.register_fake
def _magi2_ffa_block_attn_qkv_fake(
    qkv: torch.Tensor,
    gate: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope: torch.Tensor,
    modality_ids: torch.Tensor,
    q_ranges: torch.Tensor,
    k_ranges: torch.Tensor,
    num_modality: int,
    num_q: int,
    num_kv: int,
    head_dim: int,
    eps: float,
    softmax_scale: float,
    sp_group_key: int,
) -> torch.Tensor:
    return qkv.new_empty((qkv.shape[0], num_q * head_dim))
