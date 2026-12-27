"""NVIDIA kernels for MAGI-2. Process groups and graph boundaries belong to the model."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.utils.weak import WeakTensorKeyDictionary
from triton.language.extra.cuda import libdevice

from . import ROUTE_NORM_EPS, SWIGLU7_ALPHA, SWIGLU7_LIMIT, staging_buffer

try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language.nvidia.hopper import (
        fence_async_shared,
        mbarrier,
        tma,
        warpgroup_mma,
        warpgroup_mma_wait,
    )
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

    _HAS_GLUON = True
except ImportError:
    _HAS_GLUON = False

try:
    from flash_attn_interface import flash_attn_func as _fa3_func
except ImportError:
    _fa3_func = None

try:
    from magi_attention.api import flex_flash_attn_func as _magi_flex_flash_attn_func
except ImportError:
    _magi_flex_flash_attn_func = None


_NUM_SMS_CACHE: dict[int, int] = {}
_TRITON_ALLOC_SET = False
_GATE_BF16X3_CACHE = WeakTensorKeyDictionary()


def clear_cache():
    _GATE_BF16X3_CACHE.clear()


def _ensure_triton_allocator(device: torch.device) -> int:
    global _TRITON_ALLOC_SET
    if not _TRITON_ALLOC_SET:
        triton.set_allocator(lambda size, align, stream: torch.empty(size, device="cuda", dtype=torch.int8))
        _TRITON_ALLOC_SET = True
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _NUM_SMS_CACHE:
        _NUM_SMS_CACHE[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _NUM_SMS_CACHE[idx]


@triton.jit
def _swiglu7_kernel(x_ptr, out_ptr, n_rows, half_cols: tl.constexpr, alpha, limit, INTERLEAVED: tl.constexpr, BLOCK_C: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1) * BLOCK_C
    offs = col_block + tl.arange(0, BLOCK_C)
    mask = offs < half_cols
    base_in = row * (2 * half_cols) + (2 * offs if INTERLEAVED else offs)
    g = tl.load(x_ptr + base_in, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(x_ptr + base_in + (1 if INTERLEAVED else half_cols), mask=mask, other=0.0).to(tl.float32)
    g = tl.minimum(g, limit)
    u = tl.minimum(tl.maximum(u, -limit), limit)
    sigmoid = tl.sigmoid(alpha * g) if INTERLEAVED else tl.div_rn(1.0, 1.0 + libdevice.exp(-alpha * g))
    val = g * sigmoid * (u + 1.0)
    tl.store(out_ptr + row * half_cols + offs, val.to(out_ptr.dtype.element_ty), mask=mask)


def swiglu7(x, interleaved=True):
    if not x.is_contiguous():
        x = x.contiguous()
    out_shape = (*x.shape[:-1], x.shape[-1] // 2)
    out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
    half_cols = out_shape[-1]
    n_rows = x.numel() // x.shape[-1]
    block_c = min(1024, triton.next_power_of_2(half_cols))
    _swiglu7_kernel[(n_rows, triton.cdiv(half_cols, block_c))](
        x,
        out,
        n_rows,
        half_cols=half_cols,
        INTERLEAVED=interleaved,
        alpha=SWIGLU7_ALPHA,
        limit=SWIGLU7_LIMIT,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return out


def magi2_split_bf16x3(w: torch.Tensor) -> torch.Tensor:
    """Split FP32 weight [..] into BF16 [3, ..] such that w == hi + mid + lo to FP32 precision."""
    w = w.float()
    hi = w.bfloat16()
    r = w - hi.float()
    mid = r.bfloat16()
    lo = (r - mid.float()).bfloat16()
    return torch.stack([hi, mid, lo]).contiguous()


def get_gate_bf16x3(gate_fp32: torch.Tensor) -> torch.Tensor:
    """Return cached BF16x3 decomposition of an FP32 router gate parameter."""
    try:
        ver = gate_fp32._version
    except RuntimeError:
        ver = 0
    key = (gate_fp32.data_ptr(), ver, tuple(gate_fp32.shape), gate_fp32.device)
    cached = _GATE_BF16X3_CACHE.get(gate_fp32)
    if cached is not None and cached[0] == key:
        return cached[1]
    gate3 = magi2_split_bf16x3(gate_fp32)
    _GATE_BF16X3_CACHE[gate_fp32] = (key, gate3)
    return gate3


@triton.jit
def _route_tokens_kernel(
    tok_ptr,
    gate_ptr,
    bias_ptr,
    ids_ptr,
    w_ptr,
    cnt_ptr,
    rank_ptr,
    tokens,
    heads,
    route_scale,
    norm_eps,
    D: tl.constexpr,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
    NORM: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GSTRIDE: tl.constexpr,
):
    head = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64) * BT + tl.arange(0, BT)
    tmask = t < tokens
    e = tl.arange(0, E)
    dd = tl.arange(0, BD)
    acc = tl.zeros([BT, E], dtype=tl.float32)
    for d0 in tl.static_range(0, D, BD):
        x = tl.load(
            tok_ptr + (t[:, None] * heads + head) * D + d0 + dd[None, :],
            mask=tmask[:, None],
            other=0.0,
        )
        off = (head * E + e[None, :]) * D + d0 + dd[:, None]
        acc = tl.dot(x, tl.load(gate_ptr + off), acc)
        acc = tl.dot(x, tl.load(gate_ptr + GSTRIDE + off), acc)
        acc = tl.dot(x, tl.load(gate_ptr + 2 * GSTRIDE + off), acc)
    score = tl.sigmoid(acc)
    bias = tl.load(bias_ptr + head * E + e)
    biased = score + bias[None, :]
    kk = tl.arange(0, BLOCK_K)
    sel_ids = tl.zeros([BT, BLOCK_K], dtype=tl.int32)
    sel_w = tl.zeros([BT, BLOCK_K], dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        best = tl.max(biased, axis=1)
        idx = tl.min(tl.where(biased == best[:, None], e[None, :], E), axis=1)
        hit = e[None, :] == idx[:, None]
        wk = tl.sum(tl.where(hit, score, 0.0), axis=1)
        sel_ids = tl.where(kk[None, :] == k, idx[:, None], sel_ids)
        sel_w = tl.where(kk[None, :] == k, wk[:, None], sel_w)
        biased = tl.where(hit, float("-inf"), biased)
        rank = tl.atomic_add(cnt_ptr + head * E + idx, 1, mask=tmask, sem="relaxed")
        tl.store(rank_ptr + (t * heads + head) * TOP_K + k, rank, mask=tmask)
    if NORM:
        total = tl.sum(tl.abs(sel_w), axis=1)
        sel_w = sel_w / tl.maximum(total, norm_eps)[:, None]
    sel_w = sel_w * route_scale
    row = t * heads + head
    m = tmask[:, None] & (kk[None, :] < TOP_K)
    tl.store(
        ids_ptr + row[:, None] * TOP_K + kk[None, :],
        (sel_ids + (head * E).to(tl.int32)).to(ids_ptr.dtype.element_ty),
        mask=m,
    )
    tl.store(w_ptr + row[:, None] * TOP_K + kk[None, :], sel_w, mask=m)


def magi2_route_tokens(
    tokens: torch.Tensor,
    gate3: torch.Tensor,
    expert_bias: torch.Tensor,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    norm_eps: float = ROUTE_NORM_EPS,
    ids_dtype: torch.dtype = torch.int32,
):
    """Fused routing on tokens `[T, H, D]` bf16 and gate3 `[3, H*E, D]` bf16."""
    num_tokens, heads, dim = tokens.shape
    experts = gate3.shape[1] // heads
    tokens = tokens.contiguous()
    if dim % 64 or experts < 16 or (experts & (experts - 1)):
        return None
    ids = torch.empty((num_tokens * heads, top_k), dtype=ids_dtype, device=tokens.device)
    weights = torch.empty((num_tokens * heads, top_k), dtype=torch.float32, device=tokens.device)
    counts = torch.zeros((heads * experts,), dtype=torch.int32, device=tokens.device)
    ranks = torch.empty((num_tokens * heads, top_k), dtype=torch.int32, device=tokens.device)
    bt = 64
    _route_tokens_kernel[(heads, triton.cdiv(num_tokens, bt))](
        tokens,
        gate3,
        expert_bias,
        ids,
        weights,
        counts,
        ranks,
        num_tokens,
        heads,
        route_scale,
        norm_eps,
        D=dim,
        E=experts,
        TOP_K=top_k,
        NORM=route_norm and top_k > 1,
        BT=bt,
        BD=64,
        BLOCK_K=triton.next_power_of_2(top_k),
        GSTRIDE=gate3[0].numel(),
        num_warps=8,
    )
    return ids, weights, ranks, counts


@triton.jit
def _align_scan_kernel(cnt_ptr, off_ptr, npp_ptr, E, BM: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.arange(0, BLOCK)
    c = tl.load(cnt_ptr + e, mask=e < E, other=0)
    p = (c + BM - 1) // BM * BM
    incl = tl.cumsum(p, 0)
    tl.store(off_ptr + e, incl - p, mask=e < E)
    tl.store(npp_ptr, tl.sum(p, 0))


@triton.jit
def _scatter_bf16_kernel(
    tok_ptr,
    ids_ptr,
    rank_ptr,
    off_ptr,
    a_ptr,
    pos_ptr,
    blk_e_ptr,
    n_rows,
    D: tl.constexpr,
    TOP_K: tl.constexpr,
    BM: tl.constexpr,
    R: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    rm = r < n_rows
    d = tl.arange(0, D)
    x = tl.load(tok_ptr + r[:, None] * D + d[None, :], mask=rm[:, None])
    for k in tl.static_range(TOP_K):
        e = tl.load(ids_ptr + r * TOP_K + k, mask=rm, other=0)
        rk = tl.load(rank_ptr + r * TOP_K + k, mask=rm, other=0)
        dest = tl.load(off_ptr + e, mask=rm, other=0) + rk
        tl.store(a_ptr + dest.to(tl.int64)[:, None] * D + d[None, :], x, mask=rm[:, None])
        tl.store(pos_ptr + r * TOP_K + k, dest, mask=rm)
        tl.store(blk_e_ptr + dest // BM, e.to(tl.int32), mask=rm & (rk % BM == 0))


@triton.jit
def _combine_kernel(
    y_ptr,
    pos_ptr,
    w_ptr,
    out_ptr,
    D: tl.constexpr,
    TOP_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, D)
    acc = tl.zeros([D], dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        p = tl.load(pos_ptr + row * TOP_K + k).to(tl.int64)
        w = tl.load(w_ptr + row * TOP_K + k)
        acc += w * tl.load(y_ptr + p * D + d).to(tl.float32)
    tl.store(out_ptr + row * D + d, acc.to(out_ptr.dtype.element_ty))


@triton.jit
def _down_bf16_kernel(
    h_ptr,
    w_ptr,
    blk_e_ptr,
    npp_ptr,
    y_ptr,
    m_max,
    num_w_rows,
    NUM_SMS: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    start = tl.program_id(0)
    NT: tl.constexpr = N // BN
    KT: tl.constexpr = K // BK
    tiles = (tl.load(npp_ptr) // BM) * NT
    hd = tl.make_tensor_descriptor(h_ptr, shape=[m_max, K], strides=[K, 1], block_shape=[BM, BK])
    wd = tl.make_tensor_descriptor(w_ptr, shape=[num_w_rows, K], strides=[K, 1], block_shape=[BN, BK])
    yd = tl.make_tensor_descriptor(y_ptr, shape=[m_max, N], strides=[N, 1], block_shape=[BM, BN])
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    ki = -1
    tile = start - NUM_SMS
    pm = 0
    pn = 0
    e = 0
    for _ in tl.range(0, tl.cdiv(tiles - start, NUM_SMS) * KT, flatten=True):
        ki = tl.where(ki == KT - 1, 0, ki + 1)
        if ki == 0:
            tile += NUM_SMS
            pm = tile // NT
            pn = tile % NT
            e = tl.maximum(tl.load(blk_e_ptr + pm), 0)
        x = hd.load([pm * BM, ki * BK])
        y = wd.load([e * N + pn * BN, ki * BK])
        acc = tl.dot(x, y.T, acc)
        if ki == KT - 1:
            yd.store([pm * BM, pn * BN], acc.to(y_ptr.dtype.element_ty))
            acc = tl.zeros([BM, BN], dtype=tl.float32)


@triton.jit
def _up_swiglu_bf16_ws_kernel(
    a_ptr,
    w_ptr,
    blk_e_ptr,
    npp_ptr,
    h_ptr,
    m_max,
    num_w_rows,
    alpha,
    limit,
    NUM_SMS: tl.constexpr,
    K: tl.constexpr,
    N2: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    TANH: tl.constexpr = False,
):
    start = tl.program_id(0)
    NT: tl.constexpr = N2 // BN
    tiles = (tl.load(npp_ptr) // BM) * NT
    ad = tl.make_tensor_descriptor(a_ptr, shape=[m_max, K], strides=[K, 1], block_shape=[BM, BK])
    wd = tl.make_tensor_descriptor(w_ptr, shape=[num_w_rows, K], strides=[K, 1], block_shape=[BN, BK])
    hd = tl.make_tensor_descriptor(h_ptr, shape=[m_max, N2 // 2], strides=[N2 // 2, 1], block_shape=[BM, BN // 2])
    for tile in tl.range(start, tiles, NUM_SMS, flatten=True, warp_specialize=True):
        pm = tile // NT
        pn = tile % NT
        e = tl.maximum(tl.load(blk_e_ptr + pm), 0)
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for ki in range(K // BK):
            acc = tl.dot(ad.load([pm * BM, ki * BK]), wd.load([e * N2 + pn * BN, ki * BK]).T, acc)
        g, u = tl.split(tl.reshape(acc, (BM, BN // 2, 2)))
        g = tl.minimum(g, limit)
        u = tl.minimum(tl.maximum(u, -limit), limit)
        if TANH:
            half = 0.5 * g
            th = tl.inline_asm_elementwise(
                "tanh.approx.f32 $0, $1;",
                "=r,r",
                [alpha * half],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
            hv = (half * th + half) * (u + 1.0)
        else:
            hv = g * tl.sigmoid(alpha * g) * (u + 1.0)
        hd.store([pm * BM, pn * (BN // 2)], hv.to(h_ptr.dtype.element_ty))


@triton.jit
def _down_bf16_ws_kernel(
    h_ptr,
    w_ptr,
    blk_e_ptr,
    npp_ptr,
    y_ptr,
    m_max,
    num_w_rows,
    NUM_SMS: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    start = tl.program_id(0)
    NT: tl.constexpr = N // BN
    tiles = (tl.load(npp_ptr) // BM) * NT
    hd = tl.make_tensor_descriptor(h_ptr, shape=[m_max, K], strides=[K, 1], block_shape=[BM, BK])
    wd = tl.make_tensor_descriptor(w_ptr, shape=[num_w_rows, K], strides=[K, 1], block_shape=[BN, BK])
    yd = tl.make_tensor_descriptor(y_ptr, shape=[m_max, N], strides=[N, 1], block_shape=[BM, BN])
    for tile in tl.range(start, tiles, NUM_SMS, flatten=True, warp_specialize=True):
        pm = tile // NT
        pn = tile % NT
        e = tl.maximum(tl.load(blk_e_ptr + pm), 0)
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for ki in range(K // BK):
            acc = tl.dot(hd.load([pm * BM, ki * BK]), wd.load([e * N + pn * BN, ki * BK]).T, acc)
        yd.store([pm * BM, pn * BN], acc.to(y_ptr.dtype.element_ty))


if _HAS_GLUON:

    @gluon.jit
    def _gl_up_load(
        a_desc,
        w_desc,
        blk_e_ptr,
        npp_ptr,
        a_smem,
        b_smem,
        a_ready,
        a_empty,
        b_ready,
        b_empty,
        NUM_SMS: gl.constexpr,
        N2: gl.constexpr,
        BM: gl.constexpr,
        BN: gl.constexpr,
        BK: gl.constexpr,
        KT: gl.constexpr,
        S: gl.constexpr,
    ):
        nblk = gl.load(npp_ptr) // BM
        NT: gl.constexpr = N2 // BN
        bi = 0
        it = 0
        for pm in range(gl.program_id(0), nblk, NUM_SMS):
            mbarrier.wait(a_empty, (bi & 1) ^ 1)
            mbarrier.expect(a_ready, KT * a_desc.block_type.nbytes)
            for ki in gl.static_range(KT):
                tma.async_copy_global_to_shared(a_desc, [pm * BM, ki * BK], a_ready, a_smem.index(ki))
            e = gl.maximum(gl.load(blk_e_ptr + pm), 0)
            for pn in range(NT):
                for ki in gl.static_range(KT):
                    s = it % S
                    mbarrier.wait(b_empty.index(s), ((it // S) & 1) ^ 1)
                    mbarrier.expect(b_ready.index(s), w_desc.block_type.nbytes)
                    tma.async_copy_global_to_shared(
                        w_desc,
                        [e * N2 + pn * BN, ki * BK],
                        b_ready.index(s),
                        b_smem.index(s),
                    )
                    it += 1
            bi += 1

    @gluon.jit
    def _gl_up_mma(
        h_desc,
        npp_ptr,
        a_smem,
        b_smem,
        epi_smem,
        a_ready,
        a_empty,
        b_ready,
        b_empty,
        turn,
        alpha,
        limit,
        CID: gl.constexpr,
        NUM_SMS: gl.constexpr,
        N2: gl.constexpr,
        BM: gl.constexpr,
        BN: gl.constexpr,
        KT: gl.constexpr,
        S: gl.constexpr,
    ):
        nblk = gl.load(npp_ptr) // BM
        NT: gl.constexpr = N2 // BN
        mma_layout: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BN, 16])
        epi = epi_smem.index(CID)
        bi = 0
        tc = 0
        for pm in range(gl.program_id(0), nblk, NUM_SMS):
            mbarrier.wait(a_ready, bi & 1)
            for pn in range(CID, NT, 2):
                it = (bi * NT + pn) * KT
                mbarrier.wait(turn.index(CID), tc & 1)
                acc = gl.zeros([BM, BN], gl.float32, mma_layout)
                for ki in gl.static_range(KT):
                    s = (it + ki) % S
                    mbarrier.wait(b_ready.index(s), ((it + ki) // S) & 1)
                    acc = warpgroup_mma(
                        a_smem.index(ki),
                        b_smem.index(s).permute((1, 0)),
                        acc,
                        is_async=True,
                    )
                    acc = warpgroup_mma_wait(1, deps=[acc])
                    if ki > 0:
                        mbarrier.arrive(b_empty.index((it + ki - 1) % S))
                mbarrier.arrive(turn.index(1 - CID))
                acc = warpgroup_mma_wait(0, deps=[acc])
                mbarrier.arrive(b_empty.index((it + KT - 1) % S))
                tc += 1
                g, u = gl.split(gl.reshape(acc, [BM, BN // 2, 2]))
                g = gl.minimum(g, limit)
                u = gl.minimum(gl.maximum(u, -limit), limit)
                half = 0.5 * g
                th = gl.inline_asm_elementwise(
                    "tanh.approx.f32 $0, $1;",
                    "=r,r",
                    [alpha * half],
                    dtype=gl.float32,
                    is_pure=True,
                    pack=1,
                )
                hv = ((half * th + half) * (u + 1.0)).to(gl.bfloat16)
                tma.store_wait(0)
                epi.store(hv)
                fence_async_shared()
                tma.async_copy_shared_to_global(h_desc, [pm * BM, pn * (BN // 2)], epi)
            mbarrier.arrive(a_empty)
            bi += 1
        tma.store_wait(0)

    @gluon.jit
    def _gl_up_swiglu_kernel(
        a_desc,
        w_desc,
        h_desc,
        blk_e_ptr,
        npp_ptr,
        alpha,
        limit,
        NUM_SMS: gl.constexpr,
        N2: gl.constexpr,
        BM: gl.constexpr,
        BN: gl.constexpr,
        BK: gl.constexpr,
        KT: gl.constexpr,
        S: gl.constexpr,
    ):
        a_smem = gl.allocate_shared_memory(gl.bfloat16, [KT, BM, BK], a_desc.layout)
        b_smem = gl.allocate_shared_memory(gl.bfloat16, [S, BN, BK], w_desc.layout)
        epi_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, BN // 2], h_desc.layout)
        a_ready = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        a_empty = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        b_ready = gl.allocate_shared_memory(gl.int64, [S, 1], mbarrier.MBarrierLayout())
        b_empty = gl.allocate_shared_memory(gl.int64, [S, 1], mbarrier.MBarrierLayout())
        turn = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
        mbarrier.init(a_ready, count=1)
        mbarrier.init(a_empty, count=2)
        for i in gl.static_range(2):
            mbarrier.init(turn.index(i), count=1)
        for i in gl.static_range(S):
            mbarrier.init(b_ready.index(i), count=1)
            mbarrier.init(b_empty.index(i), count=1)
        mbarrier.arrive(turn.index(0))
        gl.warp_specialize(
            [
                (_gl_up_mma, (h_desc, npp_ptr, a_smem, b_smem, epi_smem, a_ready, a_empty, b_ready, b_empty, turn, alpha, limit, 0, NUM_SMS, N2, BM, BN, KT, S)),
                (_gl_up_mma, (h_desc, npp_ptr, a_smem, b_smem, epi_smem, a_ready, a_empty, b_ready, b_empty, turn, alpha, limit, 1, NUM_SMS, N2, BM, BN, KT, S)),
                (_gl_up_load, (a_desc, w_desc, blk_e_ptr, npp_ptr, a_smem, b_smem, a_ready, a_empty, b_ready, b_empty, NUM_SMS, N2, BM, BN, BK, KT, S)),
            ],
            [4, 1],
            [232, 40],
        )


_GL_BN, _GL_BK, _GL_STAGES = 128, 64, 8


def _gluon_up_ok(a: torch.Tensor, w13: torch.Tensor, bm: int) -> bool:
    k, n2 = a.shape[1], w13.shape[1]
    return _HAS_GLUON and bm == 128 and a.is_cuda and torch.cuda.get_device_capability(a.device)[0] == 9 and k % _GL_BK == 0 and k <= 512 and n2 % (2 * _GL_BN) == 0


def _gluon_up(a, w13, blk_e, npp, h, alpha, limit, bm, num_sms):
    k, n2 = a.shape[1], w13.shape[1]
    stages = 4 if k > 256 else _GL_STAGES
    lay = gl.NVMMASharedLayout.get_default_for
    ad = TensorDescriptor.from_tensor(a, [bm, _GL_BK], lay([bm, _GL_BK], gl.bfloat16))
    wd = TensorDescriptor.from_tensor(w13.view(-1, k), [_GL_BN, _GL_BK], lay([_GL_BN, _GL_BK], gl.bfloat16))
    hd = TensorDescriptor.from_tensor(h, [bm, _GL_BN // 2], lay([bm, _GL_BN // 2], gl.bfloat16))
    _gl_up_swiglu_kernel[(num_sms,)](
        ad,
        wd,
        hd,
        blk_e,
        npp,
        alpha,
        limit,
        NUM_SMS=num_sms,
        N2=n2,
        BM=bm,
        BN=_GL_BN,
        BK=_GL_BK,
        KT=k // _GL_BK,
        S=stages,
        num_warps=4,
    )


def magi2_moe_ranked_supported(device: torch.device, head_dim: int, intermediate_size: int) -> bool:
    if device.type != "cuda" or torch.version.cuda is None or head_dim not in (64, 128, 256, 512) or intermediate_size % 128:
        return False
    major = torch.cuda.get_device_capability(device)[0]
    return (major == 9 and _HAS_GLUON) or major == 10


def magi2_moe_bf16_ranked(
    tokens: torch.Tensor,
    topk_ids: torch.Tensor,
    ranks: torch.Tensor,
    counts: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    alpha: float = SWIGLU7_ALPHA,
    limit: float = SWIGLU7_LIMIT,
    bm: int = 128,
    dn_bn: int = 256,
    dn_bk: int = 64,
    dn_cfg: tuple[int, int] = (8, 3),
) -> torch.Tensor:
    dev = tokens.device
    num_sms = _ensure_triton_allocator(dev)
    n, d = tokens.shape
    top_k = topk_ids.shape[1]
    num_experts = counts.numel()
    m_max = triton.cdiv(n * top_k + num_experts * (bm - 1), bm) * bm
    off = staging_buffer(("moe_off", dev.index), (num_experts,), torch.int32, dev)
    npp = staging_buffer(("moe_npp", dev.index), (1,), torch.int32, dev)
    _align_scan_kernel[(1,)](counts, off, npp, num_experts, BM=bm, BLOCK=triton.next_power_of_2(num_experts), num_warps=8)
    a = staging_buffer(("moe_a", dev.index), (m_max, d), torch.bfloat16, dev)
    pos = staging_buffer(("moe_pos", dev.index), (n * top_k,), torch.int32, dev)
    blk_e = staging_buffer(("moe_blke", dev.index), (m_max // bm,), torch.int32, dev)
    r_rows = 16
    _scatter_bf16_kernel[(triton.cdiv(n, r_rows),)](
        tokens.contiguous(),
        topk_ids,
        ranks,
        off,
        a,
        pos,
        blk_e,
        n,
        D=d,
        TOP_K=top_k,
        BM=bm,
        R=r_rows,
        num_warps=4,
    )

    n2, inter = w13.shape[1], w13.shape[1] // 2
    h = staging_buffer(("moe_h", dev.index), (m_max, inter), torch.bfloat16, dev)
    major = torch.cuda.get_device_capability(dev)[0]
    if major == 9 and _gluon_up_ok(a, w13, bm):
        _gluon_up(a, w13.contiguous(), blk_e, npp, h, alpha, limit, bm, num_sms)
        down_kernel, down_cfg = _down_bf16_kernel, dn_cfg
    elif major == 10:
        _up_swiglu_bf16_ws_kernel[(num_sms,)](
            a,
            w13,
            blk_e,
            npp,
            h,
            m_max,
            w13.shape[0] * n2,
            alpha,
            limit,
            NUM_SMS=num_sms,
            K=d,
            N2=n2,
            BM=bm,
            BN=256,
            BK=min(64, d),
            TANH=True,
            num_warps=4,
            num_stages=4,
        )
        down_kernel, down_cfg = _down_bf16_ws_kernel, (4, 3)
    else:
        raise ValueError("magi2_moe_bf16_ranked requires sm90 with Gluon or sm100")

    y = staging_buffer(("moe_y", dev.index), (m_max, d), torch.bfloat16, dev)
    down_kernel[(num_sms,)](
        h,
        w2,
        blk_e,
        npp,
        y,
        m_max,
        w2.shape[0] * d,
        NUM_SMS=num_sms,
        K=inter,
        N=d,
        BM=bm,
        BN=min(dn_bn, d),
        BK=dn_bk,
        num_warps=down_cfg[0],
        num_stages=down_cfg[1],
    )
    out = torch.empty((n, d), dtype=tokens.dtype, device=dev)
    _combine_kernel[(n,)](y, pos, topk_weights.float().contiguous(), out, D=d, TOP_K=top_k)
    return out


def ranked_moe(tokens, gate, expert_bias, w13, w2, top_k, route_scale, route_norm, score_func):
    head_dim = tokens.shape[2]
    if tokens.dtype != torch.bfloat16 or score_func != "sigmoid" or not magi2_moe_ranked_supported(tokens.device, head_dim, w13.shape[1] // 2):
        return None
    routed = magi2_route_tokens(tokens, get_gate_bf16x3(gate), expert_bias, top_k, route_scale, route_norm)
    if routed is None:
        return None
    ids, weights, ranks, counts = routed
    return magi2_moe_bf16_ranked(tokens.reshape(-1, head_dim), ids, ranks, counts, weights, w13.bfloat16(), w2.bfloat16()).view_as(tokens)


@triton.jit
def _mhc_rmsnorm_proj_kernel(
    streams_ptr,
    w_ptr,
    alpha_pre_ptr,
    bias_pre_ptr,
    gate_pre_ptr,
    h_post_ptr,
    h_res_ptr,
    T,
    matmul_scale,
    eps,
    K: tl.constexpr,
    NUM_STREAM: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    N_PAD: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    t = pid * BT + tl.arange(0, BT)
    tmask = t < T
    k_offs = tl.arange(0, BK)
    n_offs = tl.arange(0, N_PAD)
    acc = tl.zeros([BT, N_PAD], dtype=tl.float32)
    sum_sq = tl.zeros([BT], dtype=tl.float32)
    for k0 in tl.range(0, K, BK):
        xb = tl.load(streams_ptr + t[:, None] * K + k0 + k_offs[None, :], mask=tmask[:, None], other=0.0)
        xf = xb.to(tl.float32)
        sum_sq += tl.sum(xf * xf, axis=1)
        wb = tl.load(w_ptr + (k0 + k_offs[:, None]) * N_PAD + n_offs[None, :])
        acc = tl.dot(xb, wb, acc)
    inv_rms = tl.rsqrt(sum_sq * (1.0 / K) + eps)
    fused = acc * inv_rms[:, None]

    offs_n = tl.arange(0, NUM_STREAM)
    f_t = tl.reshape(fused, (BT, 8, NUM_STREAM))
    # Columns 0..3 -> h_pre (slice 0), columns 4..7 -> h_post (slice 1), columns 8..23 -> h_res.
    h_pre = tl.sum(tl.where((tl.arange(0, 8)[None, :, None] == 0), f_t, 0.0), axis=1)
    h_post = tl.sum(tl.where((tl.arange(0, 8)[None, :, None] == 1), f_t, 0.0), axis=1)
    a_pre = tl.load(alpha_pre_ptr)
    b_pre = tl.load(bias_pre_ptr + offs_n)
    gate_pre = tl.sigmoid(a_pre * matmul_scale * h_pre + b_pre[None, :])
    tl.store(gate_pre_ptr + t[:, None] * NUM_STREAM + offs_n[None, :], gate_pre, mask=tmask[:, None])
    tl.store(h_post_ptr + t[:, None] * NUM_STREAM + offs_n[None, :], h_post, mask=tmask[:, None])

    offs_res = tl.arange(0, NUM_STREAM * NUM_STREAM)
    res_mask = n_offs[:, None] == (8 + offs_res[None, :])
    h_res = tl.sum(tl.where(res_mask[None, :, :], fused[:, :, None], 0.0), axis=1)
    tl.store(h_res_ptr + t[:, None] * (NUM_STREAM * NUM_STREAM) + offs_res[None, :], h_res, mask=tmask[:, None])


@triton.jit
def _mhc_mix_input_rmsnorm_kernel(
    streams_ptr,
    gate_pre_ptr,
    out_nw_ptr,
    mod_ptr,
    out_ptr,
    hidden,
    eps,
    NUM_STREAM: tl.constexpr,
    out_num_modality: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < hidden
    acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    for j in tl.static_range(NUM_STREAM):
        g = tl.load(gate_pre_ptr + token * NUM_STREAM + j).to(streams_ptr.dtype.element_ty).to(tl.float32)
        s = tl.load(streams_ptr + (token * NUM_STREAM + j) * hidden + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        acc += g * s
    x_bf = acc.to(streams_ptr.dtype.element_ty)
    x_f = tl.where(mask_c, x_bf.to(tl.float32), 0.0)
    inv_rms = tl.rsqrt(tl.sum(x_f * x_f, axis=0) * (1.0 / hidden) + eps)
    if out_num_modality == 1:
        nw = tl.load(out_nw_ptr + offs_c, mask=mask_c, other=0.0)
    else:
        mod = tl.load(mod_ptr + token)
        nw = tl.load(out_nw_ptr + mod * hidden + offs_c, mask=mask_c, other=0.0)
    out = x_f * inv_rms * nw
    tl.store(out_ptr + token * hidden + offs_c, out.to(out_ptr.dtype.element_ty), mask=mask_c)


@triton.jit
def _mhc_sinkhorn_post_kernel(
    h_post_ptr,
    h_res_ptr,
    post_ptr,
    res_ptr,
    T,
    alpha_post_ptr,
    alpha_res_ptr,
    matmul_scale,
    bias_post_ptr,
    b_res_ptr,
    eps,
    ITERS: tl.constexpr,
    N: tl.constexpr,
    BT: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    t = pid * BT + tl.arange(0, BT)
    tmask = t < T
    offs_n = tl.arange(0, N)
    offs_nn = tl.arange(0, N * N)

    h_post = tl.load(h_post_ptr + t[:, None] * N + offs_n[None, :], mask=tmask[:, None], other=0.0)
    alpha_post = tl.load(alpha_post_ptr)
    b_post = tl.load(bias_post_ptr + offs_n)
    post = 2.0 * tl.sigmoid(alpha_post * matmul_scale * h_post + b_post[None, :])
    tl.store(post_ptr + t[:, None] * N + offs_n[None, :], post, mask=tmask[:, None])

    h_res = tl.load(h_res_ptr + t[:, None] * (N * N) + offs_nn[None, :], mask=tmask[:, None], other=0.0)
    alpha_res = tl.load(alpha_res_ptr)
    b_res = tl.load(b_res_ptr + offs_nn)
    h = alpha_res * matmul_scale * h_res + b_res[None, :]
    m = tl.exp(h - tl.max(h, axis=1)[:, None])
    m = tl.reshape(m, (BT, N, N))
    for _ in tl.static_range(ITERS):
        m = m / (tl.sum(m, axis=1)[:, None, :] + eps)
        m = m / (tl.sum(m, axis=2)[:, :, None] + eps)
    tl.store(res_ptr + t[:, None] * (N * N) + offs_nn[None, :], tl.reshape(m, (BT, N * N)), mask=tmask[:, None])


@triton.jit
def _mhc_mix_output_kernel(
    streams_ptr,
    block_out_ptr,
    post_ptr,
    res_ptr,
    out_ptr,
    hidden,
    NUM_STREAM: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    token = tl.program_id(0)
    offs_c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < hidden
    offs_n = tl.arange(0, NUM_STREAM)

    acc = tl.zeros([NUM_STREAM, BLOCK_C], dtype=tl.float32)
    for j in tl.static_range(NUM_STREAM):
        stream = tl.load(streams_ptr + (token * NUM_STREAM + j) * hidden + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        res = tl.load(res_ptr + token * NUM_STREAM * NUM_STREAM + offs_n * NUM_STREAM + j)
        acc += res[:, None] * stream[None, :]

    written = tl.load(block_out_ptr + token * hidden + offs_c, mask=mask_c, other=0.0)
    post = tl.load(post_ptr + token * NUM_STREAM + offs_n)
    acc += post[:, None] * written.to(tl.float32)[None, :]

    tl.store(
        out_ptr + (token * NUM_STREAM + offs_n[:, None]) * hidden + offs_c[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=mask_c[None, :],
    )


def mhc_pre_norm(streams, w_phi_pad, alpha_pre, bias_pre, matmul_scale, mhc_eps, out_norm_weight, out_norm_eps, modality_ids, runs, out_num_modality):
    tokens, num_stream, hidden = streams.shape
    k_dim = num_stream * hidden
    block_c = triton.next_power_of_2(hidden)
    if num_stream != 4 or k_dim % 128 or streams.dtype != torch.bfloat16 or block_c > 8192:
        return None
    if not streams.is_contiguous():
        streams = streams.contiguous()
    dev = streams.device
    gate_pre = staging_buffer(("mhc_gpre", dev.index), (tokens, num_stream), torch.float32, dev)
    h_post = torch.empty((tokens, num_stream), dtype=torch.float32, device=dev)
    h_res = torch.empty((tokens, num_stream, num_stream), dtype=torch.float32, device=dev)
    x_norm = torch.empty((tokens, hidden), dtype=streams.dtype, device=dev)

    alpha_pre_f = alpha_pre.float().contiguous()
    bias_pre_f = bias_pre.float().contiguous()
    bt = 64
    for start, count, mod in runs:
        _mhc_rmsnorm_proj_kernel[(triton.cdiv(count, bt),)](
            streams[start:],
            w_phi_pad[mod],
            alpha_pre_f,
            bias_pre_f,
            gate_pre[start:],
            h_post[start:],
            h_res[start:],
            count,
            matmul_scale,
            mhc_eps,
            K=k_dim,
            NUM_STREAM=num_stream,
            BT=bt,
            BK=128,
            N_PAD=32,
            num_warps=4,
        )

    _mhc_mix_input_rmsnorm_kernel[(tokens,)](
        streams,
        gate_pre,
        out_norm_weight.float().contiguous(),
        modality_ids.contiguous(),
        x_norm,
        hidden,
        out_norm_eps,
        NUM_STREAM=num_stream,
        out_num_modality=out_num_modality,
        BLOCK_C=block_c,
        num_warps=8,
    )
    return x_norm, h_post, h_res


def mhc_mix_output(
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
) -> torch.Tensor | None:
    tokens, num_stream, hidden = streams.shape
    if num_stream != 4:
        return None
    if not streams.is_contiguous():
        streams = streams.contiguous()
    if not block_out.is_contiguous():
        block_out = block_out.contiguous()
    dev = streams.device
    post = staging_buffer(("mhc_post", dev.index), (tokens, num_stream), torch.float32, dev)
    res = staging_buffer(("mhc_res", dev.index), (tokens, num_stream, num_stream), torch.float32, dev)
    _mhc_sinkhorn_post_kernel[(triton.cdiv(tokens, 64),)](
        h_post.contiguous(),
        h_res.contiguous(),
        post,
        res,
        tokens,
        alpha_post.float().contiguous(),
        alpha_res.float().contiguous(),
        matmul_scale,
        bias_post.float().contiguous(),
        bias_res.float().contiguous().view(-1),
        eps,
        ITERS=sinkhorn_iters,
        N=num_stream,
        BT=64,
        num_warps=4,
    )
    out = torch.empty(streams.shape, dtype=streams.dtype, device=dev)
    block_c = min(1024, triton.next_power_of_2(hidden))
    _mhc_mix_output_kernel[(tokens, triton.cdiv(hidden, block_c))](
        streams,
        block_out,
        post,
        res,
        out,
        hidden,
        NUM_STREAM=num_stream,
        BLOCK_C=block_c,
        num_warps=8,
    )
    return out


@triton.jit
def _qknorm_rope_pack_kernel(
    qkv_ptr,
    qn_w_ptr,
    kn_w_ptr,
    rope_ptr,
    mod_ptr,
    out_ptr,
    T,
    qkv_stride_t: tl.int64,
    eps,
    num_q: tl.constexpr,
    num_kv: tl.constexpr,
    sp_size: tl.constexpr,
    local_q: tl.constexpr,
    local_kv: tl.constexpr,
    num_modality: tl.constexpr,
    D: tl.constexpr,
    ROT_D: tl.constexpr,
    BT: tl.constexpr,
):
    h = tl.program_id(0)
    t = tl.program_id(1).to(tl.int64) * BT + tl.arange(0, BT)
    tmask = t < T

    local_heads: tl.constexpr = local_q + 2 * local_kv
    HALF_ROT: tl.constexpr = ROT_D // 2

    if h < num_q:
        sp_r = h // local_q
        dest_h = h % local_q
    elif h < num_q + num_kv:
        hk = h - num_q
        sp_r = hk // local_kv
        dest_h = local_q + (hk % local_kv)
    else:
        hv = h - num_q - num_kv
        sp_r = hv // local_kv
        dest_h = local_q + local_kv + (hv % local_kv)

    src_base = t * qkv_stride_t + h * D
    dst_base = ((sp_r * T + t) * local_heads + dest_h) * D

    if h >= num_q + num_kv:
        d_full = tl.arange(0, D)
        val = tl.load(qkv_ptr + src_base[:, None] + d_full[None, :], mask=tmask[:, None])
        tl.store(out_ptr + dst_base[:, None] + d_full[None, :], val, mask=tmask[:, None])
        return

    PASS_D: tl.constexpr = D - ROT_D
    d64 = tl.arange(0, 64)
    d_pass = tl.arange(0, 64)
    m_rot = tmask[:, None] & (d64[None, :] < HALF_ROT)
    m_pass = tmask[:, None] & (d_pass[None, :] < PASS_D)

    a = tl.load(qkv_ptr + src_base[:, None] + d64[None, :], mask=m_rot, other=0.0).to(tl.float32)
    b = tl.load(qkv_ptr + src_base[:, None] + HALF_ROT + d64[None, :], mask=m_rot, other=0.0).to(tl.float32)
    c = tl.load(qkv_ptr + src_base[:, None] + ROT_D + d_pass[None, :], mask=m_pass, other=0.0).to(tl.float32)

    sum_sq = tl.sum(a * a, axis=1) + tl.sum(b * b, axis=1) + tl.sum(c * c, axis=1)
    inv_rms = tl.rsqrt(sum_sq * (1.0 / D) + eps)

    nw_ptr = qn_w_ptr if h < num_q else kn_w_ptr
    if num_modality == 1:
        nw_a = tl.load(nw_ptr + d64, mask=d64 < HALF_ROT, other=0.0)[None, :]
        nw_b = tl.load(nw_ptr + HALF_ROT + d64, mask=d64 < HALF_ROT, other=0.0)[None, :]
        nw_c = tl.load(nw_ptr + ROT_D + d_pass, mask=d_pass < PASS_D, other=0.0)[None, :]
    else:
        mod = tl.load(mod_ptr + t, mask=tmask, other=0)
        nw_base = mod[:, None] * D
        nw_a = tl.load(nw_ptr + nw_base + d64[None, :], mask=m_rot, other=0.0)
        nw_b = tl.load(nw_ptr + nw_base + HALF_ROT + d64[None, :], mask=m_rot, other=0.0)
        nw_c = tl.load(nw_ptr + nw_base + ROT_D + d_pass[None, :], mask=m_pass, other=0.0)

    na = a * inv_rms[:, None] * nw_a
    nb = b * inv_rms[:, None] * nw_b
    nc = c * inv_rms[:, None] * nw_c

    sin = tl.load(rope_ptr + t[:, None] * ROT_D + d64[None, :], mask=m_rot, other=0.0)
    cos = tl.load(rope_ptr + t[:, None] * ROT_D + HALF_ROT + d64[None, :], mask=m_rot, other=1.0)

    out_a = na * cos - nb * sin
    out_b = nb * cos + na * sin
    tl.store(out_ptr + dst_base[:, None] + d64[None, :], out_a.to(out_ptr.dtype.element_ty), mask=m_rot)
    tl.store(out_ptr + dst_base[:, None] + HALF_ROT + d64[None, :], out_b.to(out_ptr.dtype.element_ty), mask=m_rot)
    tl.store(out_ptr + dst_base[:, None] + ROT_D + d_pass[None, :], nc.to(out_ptr.dtype.element_ty), mask=m_pass)


@triton.jit
def _unpack_qkv_kernel(
    recv_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    S,
    local_q: tl.constexpr,
    local_kv: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
):
    lh = tl.program_id(0)
    s = tl.program_id(1).to(tl.int64) * BT + tl.arange(0, BT)
    smask = s < S
    d = tl.arange(0, D)
    local_heads: tl.constexpr = local_q + 2 * local_kv
    x = tl.load(recv_ptr + (s[:, None] * local_heads + lh) * D + d[None, :], mask=smask[:, None])
    if lh < local_q:
        tl.store(q_ptr + (s[:, None] * local_q + lh) * D + d[None, :], x, mask=smask[:, None])
    elif lh < local_q + local_kv:
        lk = lh - local_q
        tl.store(k_ptr + (s[:, None] * local_kv + lk) * D + d[None, :], x, mask=smask[:, None])
    else:
        lv = lh - local_q - local_kv
        tl.store(v_ptr + (s[:, None] * local_kv + lv) * D + d[None, :], x, mask=smask[:, None])


@triton.jit
def _unpack_out_gate_kernel(
    recv_ptr,
    gate_ptr,
    out_ptr,
    T,
    gate_stride_t: tl.int64,
    sp_size: tl.constexpr,
    local_h: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
):
    h = tl.program_id(0)
    t = tl.program_id(1).to(tl.int64) * BT + tl.arange(0, BT)
    tmask = t < T
    d = tl.arange(0, D)
    num_q: tl.constexpr = sp_size * local_h
    sp_r = h // local_h
    lh = h % local_h
    x = tl.load(recv_ptr + (((sp_r * T + t[:, None]) * local_h + lh) * D) + d[None, :], mask=tmask[:, None], other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + t * gate_stride_t + h, mask=tmask, other=0.0).to(tl.float32)
    val = x * tl.sigmoid(g)[:, None]
    tl.store(out_ptr + (t[:, None] * num_q + h) * D + d[None, :], val.to(out_ptr.dtype.element_ty), mask=tmask[:, None])


def pack_qkv(qkv, q_norm_w, k_norm_w, rope, modality_ids, num_modality, num_q, num_kv, head_dim, eps, send_buf):
    seq_local = qkv.shape[0]
    rot_d = rope.shape[-1]
    if head_dim != 128 or rot_d % 2 or not 64 <= rot_d <= 128:
        return False
    sp_size = send_buf.shape[0]
    if qkv.stride(1) != 1:
        qkv = qkv.contiguous()
    local_q = num_q // sp_size
    local_kv = num_kv // sp_size
    _qknorm_rope_pack_kernel[(num_q + 2 * num_kv, triton.cdiv(seq_local, 16))](
        qkv,
        q_norm_w.contiguous(),
        k_norm_w.contiguous(),
        rope.contiguous(),
        modality_ids.contiguous(),
        send_buf,
        seq_local,
        qkv.stride(0),
        eps,
        num_q=num_q,
        num_kv=num_kv,
        sp_size=sp_size,
        local_q=local_q,
        local_kv=local_kv,
        num_modality=num_modality,
        D=head_dim,
        ROT_D=rot_d,
        BT=16,
        num_warps=4,
    )
    return True


def unpack_qkv(recv_buf, local_q, local_kv):
    sp_size, seq_local, total_local_heads, head_dim = recv_buf.shape
    dev = recv_buf.device
    seq_full = sp_size * seq_local
    q_out = staging_buffer(("uq", dev.index), (seq_full, local_q, head_dim), recv_buf.dtype, dev)
    k_out = staging_buffer(("uk", dev.index), (seq_full, local_kv, head_dim), recv_buf.dtype, dev)
    v_out = staging_buffer(("uv", dev.index), (seq_full, local_kv, head_dim), recv_buf.dtype, dev)
    _unpack_qkv_kernel[(total_local_heads, triton.cdiv(seq_full, 16))](
        recv_buf.view(seq_full, total_local_heads, head_dim),
        q_out,
        k_out,
        v_out,
        seq_full,
        local_q=local_q,
        local_kv=local_kv,
        D=head_dim,
        BT=16,
        num_warps=4,
    )
    return q_out, k_out, v_out


def out_gate(recv_buf, gate):
    sp_size, seq_local, local_h, head_dim = recv_buf.shape
    if gate.stride(1) != 1:
        gate = gate.contiguous()
    res = torch.empty((seq_local, sp_size * local_h * head_dim), dtype=recv_buf.dtype, device=recv_buf.device)
    _unpack_out_gate_kernel[(sp_size * local_h, triton.cdiv(seq_local, 16))](
        recv_buf,
        gate,
        res,
        seq_local,
        gate.stride(0),
        sp_size=sp_size,
        local_h=local_h,
        D=head_dim,
        BT=16,
        num_warps=4,
    )
    return res


def sink_attention(q, k, v, sinks_local, used_tokens, softmax_scale):
    if _fa3_func is None or torch.cuda.get_device_capability(q.device)[0] != 9:
        return None
    total_tokens, num_heads, head_dim = q.shape
    used = used_tokens if 0 < used_tokens <= total_tokens else total_tokens
    if used <= 0:
        return q.new_zeros(total_tokens, num_heads, head_dim)
    out_raw, lse, *_ = _fa3_func(
        q[None, :used],
        k[None, :used],
        v[None, :used],
        softmax_scale=softmax_scale,
        causal=False,
        return_attn_probs=True,
    )
    out_raw = out_raw[0]
    if sinks_local is not None:
        # A virtual key with logit sink and zero value scales the live attention.
        lse_t = lse[0].transpose(0, 1)
        scale = torch.sigmoid(lse_t.float() - sinks_local.float().unsqueeze(0)).unsqueeze(-1)
        out_raw = (out_raw.float() * scale).to(q.dtype)
    if used < total_tokens:
        full = q.new_zeros(total_tokens, num_heads, head_dim)
        full[:used] = out_raw
        return full
    return out_raw


def block_attention(q, k, v, q_ranges, k_ranges, softmax_scale):
    if _magi_flex_flash_attn_func is None or torch.cuda.get_device_capability(q.device)[0] < 9:
        return None
    out, _ = _magi_flex_flash_attn_func(
        q,
        k,
        v,
        q_ranges,
        k_ranges,
        softmax_scale=softmax_scale,
        deterministic=True,
        disable_fwd_atomic_reduction=True,
        auto_range_merge=True,
    )
    return out


def grouped_moe(x, ids, probs, gate_up, down, chunk_size):
    from .cuda_moe import grouped_moe as run

    return run(x, ids, probs, gate_up, down, chunk_size)


@triton.jit
def _rms_kernel(src, dst, eps, width: tl.constexpr, BLOCK: tl.constexpr):
    cols = tl.arange(0, BLOCK)
    offset = tl.program_id(0).to(tl.int64) * width + cols
    x = tl.load(src + offset, cols < width, other=0.0).to(tl.float32)
    scale = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / width) + eps)
    tl.store(dst + offset, x * scale, cols < width)


def unscaled_rms(x, eps):
    rows, width = x.shape
    out = torch.empty(x.shape, device=x.device, dtype=torch.float32)
    _rms_kernel[(rows,)](x.contiguous(), out, eps, width, triton.next_power_of_2(width), num_warps=8, enable_fp_fusion=False)
    return out


@triton.jit
def _residual_kernel(src, dst, n_rows, BLOCK: tl.constexpr):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    off = rows[:, None] * 16 + tl.arange(0, 16)[None, :]
    x = tl.load(src + off, mask=rows[:, None] < n_rows, other=0.0)
    x = tl.reshape(x, (BLOCK, 4, 4))
    for _ in tl.static_range(20):
        # Match the reduction order of the strided column and contiguous row sums.
        even, odd = tl.split(tl.reshape(tl.permute(x, (0, 2, 1)), (BLOCK, 4, 2, 2)))
        a, c = tl.split(even)
        b, d = tl.split(odd)
        x = tl.div_rn(x, (a + b + c + d)[:, None, :] + 1e-12)
        even, odd = tl.split(tl.reshape(x, (BLOCK, 4, 2, 2)))
        x = tl.div_rn(x, (tl.sum(even, 2) + tl.sum(odd, 2))[:, :, None] + 1e-12)
    tl.store(dst + off, tl.reshape(x, (BLOCK, 16)), mask=rows[:, None] < n_rows)


@triton.jit
def _mix_input_kernel(src, gates, dst, width: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    x = tl.full((BLOCK,), 0.0, tl.float32)
    for j in tl.static_range(4):
        weight = tl.load(gates + row * 4 + j).to(tl.float32)
        v = tl.load(src + (row * 4 + j) * width + cols, cols < width, other=0.0)
        x += weight * v.to(tl.float32)
    tl.store(dst + row * width + cols, x, cols < width)


def mix_streams(s, gates, residual):
    n, _, width = s.shape
    mix = s.new_empty((n, 4, 4))
    _residual_kernel[(triton.cdiv(n, 64),)](residual, mix, n, 64)
    x = s.new_empty((n, width))
    _mix_input_kernel[(n, triton.cdiv(width, 1024))](s, gates, x, width, 1024)
    return mix, x


def merge_streams(s, block_out, post, mix):
    n, streams, width = s.shape
    output = torch.empty_like(s)
    _mhc_mix_output_kernel[(n, triton.cdiv(width, 512))](s, block_out, post, mix, output, width, streams, 512)
    return output
