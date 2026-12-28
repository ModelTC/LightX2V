# SPDX-License-Identifier: Apache-2.0
# SageAttention copyright 2024 Jintao Zhang, Haofeng Huang
# Adapted from SageAttention-gemini (sageattention/triton/
# attn_qk_int8_sv_f8_sm90_gluon.py and attn_qk_int8_sv_f8_sm90.py).
# Modified for MAGI-2: H100 SP8 only, fixed tiling, fused sinks, call-local scratch.
"""Sage2 for Hopper. Three consumer warp groups share a staged K/V TMA pipeline."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    mbarrier,
    warpgroup_mma,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor as GlTD
from triton.tools.tensor_descriptor import TensorDescriptor as StdTD

from ..compat.gluon import tma_load

# Older Gluon versions inspect attributes in all branches when hashing a JIT kernel.
_allocate_mbarrier = getattr(mbarrier, "allocate_mbarrier", None)

_TRITON_VERSION = tuple(map(int, triton.__version__.split(".")[:2]))
# With 3.9, carrying the next K scale across iterations shortens the WGMMA
# dependency chain. Older Gluon codegen performs better loading it in-place.
_PREFETCH_K_SCALE = gl.constexpr(_TRITON_VERSION >= (3, 9))
# H100, 8:1 GQA. Below this length the synchronization cost usually outweighs K/V reuse.
_CLUSTER_MIN_TOKENS = 146_000
_CLUSTER_OVERRIDE = {"0": False, "1": True}.get(os.getenv("LIGHTX2V_SAGE2_CLUSTER", "auto"))


@triton.jit
def _quant_k_per_block_kernel(
    K_ptr,
    KM_ptr,
    K_int8_ptr,
    K_scale_ptr,
    stride_ks,
    kv_len,
    BLKK: tl.constexpr,
    D: tl.constexpr,
):
    blk = tl.program_id(0)
    t = blk.to(tl.int64) * BLKK + tl.arange(0, BLKK)
    mask = t < kv_len
    d = tl.arange(0, D)
    km = tl.load(KM_ptr + d).to(tl.float32)
    kf = tl.load(K_ptr + t[:, None] * stride_ks + d[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
    kf = tl.where(mask[:, None], kf - km[None, :], 0.0)
    amax = tl.max(tl.abs(kf))
    scale = tl.maximum(amax / 127.0, 1e-7)
    k_i8 = tl.extra.cuda.libdevice.rint(kf / scale).to(tl.int8)
    tl.store(K_int8_ptr + t[:, None] * D + d[None, :], k_i8, mask=mask[:, None])
    tl.store(K_scale_ptr + blk, scale)


@triton.jit
def _quant_v_per_channel_fp8_kernel(
    V_ptr,
    V_scale_ptr,
    V_fp8_ptr,
    stride_vs,
    kv_len,
    v_pad_len,
    BT: tl.constexpr,
    D: tl.constexpr,
):
    blk = tl.program_id(0)
    t = blk.to(tl.int64) * BT + tl.arange(0, BT)
    # QK accumulators own (2 * lane + {0, 1}) mod 8 columns per lane.
    # FP8 MMA A owns (4 * lane + {0, 1, 2, 3}) mod 16. Rotate the middle
    # three bits of each source token index, keeping both accesses contiguous.
    src = (t & ~14) | ((t & 12) >> 1) | ((t & 2) << 2)
    mask = src < kv_len
    d = tl.arange(0, D)
    v_sc = tl.load(V_scale_ptr + d)
    vf = tl.load(V_ptr + src[:, None] * stride_vs + d[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
    vq = (vf / v_sc[None, :]).to(tl.float8e4nv)
    tl.store(V_fp8_ptr + d[:, None] * v_pad_len + t[None, :], tl.trans(vq), mask=t[None, :] < v_pad_len)


@triton.jit
def _sage2_sm90_triton_splitk_kernel(
    Q_desc,
    K_desc,
    V_desc,
    O_part_ptr,
    LSE_part_ptr,
    Q_scale_ptr,
    K_scale_ptr,
    q_start,
    seg_len,
    qo_len_full,
    kv_len,
    num_splits,
    Hq: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    D: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_s = tl.program_id(2)
    start_m = q_start + pid_m * BM

    num_k_blks = tl.cdiv(kv_len, BN)
    k_per_split = tl.cdiv(num_k_blks, num_splits)
    kb_start = pid_s * k_per_split
    kb_end = tl.minimum(kb_start + k_per_split, num_k_blks)

    offs_m = start_m + tl.arange(0, BM)
    out_rows = offs_m - q_start
    m_mask = offs_m < (q_start + seg_len)
    sh_idx = pid_s * Hq + pid_h

    if kb_start >= kb_end:
        tl.store(LSE_part_ptr + sh_idx * seg_len + out_rows, tl.full([BM], -1.0e30, dtype=tl.float32), mask=m_mask)
        return

    q_tile = Q_desc.load([pid_h, start_m, 0]).reshape(BM, D)
    q_sc = tl.load(Q_scale_ptr + pid_h * qo_len_full + offs_m, mask=m_mask, other=0.0)

    m_i = tl.full([BM], -1.0e9, dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc = tl.zeros([BM, D], dtype=tl.float32)

    S_FP8_OFFSET: tl.constexpr = 8.8073549
    full_end = tl.minimum(kb_end, kv_len // BN)

    for kb in tl.range(kb_start, full_end, num_stages=NUM_STAGES):
        start_n = kb * BN
        k_tile = K_desc.load([start_n, 0])
        v_tile = V_desc.load([0, start_n])
        k_sc = tl.load(K_scale_ptr + kb)
        qk_i32 = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.int32)
        sc = q_sc * k_sc
        mi_i32 = tl.max(qk_i32, 1)
        m_ij = tl.maximum(m_i, mi_i32.to(tl.float32) * sc - S_FP8_OFFSET)
        alpha = tl.math.exp2(m_i - m_ij)
        qk_biased = (qk_i32 + 1262485504).to(tl.float32, bitcast=True)
        nm = -12582912.0 * sc - m_ij
        p = tl.math.exp2(qk_biased * sc[:, None] + nm[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        # Match the within-16 permutation in _quant_v_per_channel_fp8_kernel.
        p = tl.reshape(tl.permute(tl.reshape(p, (BM, BN // 16, 2, 4, 2)), (0, 1, 3, 2, 4)), (BM, BN))
        pv_blk = tl.dot(p.to(tl.float8e4nv), tl.trans(v_tile), max_num_imprecise_acc=BN, out_dtype=tl.float32)
        acc = acc * alpha[:, None] + pv_blk
        m_i = m_ij

    if full_end < kb_end:
        tail_start = full_end * BN
        k_mask = (tail_start + tl.arange(0, BN)) < kv_len
        k_tile = K_desc.load([tail_start, 0])
        v_tile = V_desc.load([0, tail_start])
        k_sc = tl.load(K_scale_ptr + full_end)
        qk = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.int32).to(tl.float32) * (q_sc[:, None] * k_sc)
        qk = tl.where(k_mask[None, :], qk, -1.0e9)
        m_ij = tl.maximum(m_i, tl.max(qk, 1) - S_FP8_OFFSET)
        alpha = tl.math.exp2(m_i - m_ij)
        p = tl.math.exp2(qk - m_ij[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        # Match the within-16 permutation in _quant_v_per_channel_fp8_kernel.
        p = tl.reshape(tl.permute(tl.reshape(p, (BM, BN // 16, 2, 4, 2)), (0, 1, 3, 2, 4)), (BM, BN))
        pv_blk = tl.dot(p.to(tl.float8e4nv), tl.trans(v_tile), max_num_imprecise_acc=BN, out_dtype=tl.float32)
        acc = acc * alpha[:, None] + pv_blk
        m_i = m_ij

    inv_l = 1.0 / l_i
    lse2 = m_i + tl.math.log2(l_i)
    tl.store(LSE_part_ptr + sh_idx * seg_len + out_rows, lse2, mask=m_mask)
    offs_d = tl.arange(0, D)
    tl.store(
        O_part_ptr + (sh_idx * seg_len + out_rows[:, None]) * D + offs_d[None, :],
        acc * inv_l[:, None],
        mask=m_mask[:, None],
    )


@triton.jit
def _sage2_triton_splitk_combine_kernel(
    O_part_ptr,
    LSE_part_ptr,
    V_scale_ptr,
    LC_ptr,
    Sinks_ptr,
    O_ptr,
    q_start,
    seg_len,
    qo_len_full,
    stride_os,
    stride_oh,
    Hq: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    HAS_SINKS: tl.constexpr,
    HAS_LC: tl.constexpr,
    D: tl.constexpr,
):
    row = tl.program_id(0)
    pid_h = tl.program_id(1)
    if row >= seg_len:
        return
    offs_d = tl.arange(0, D)
    lse_max = -1.0e30
    for s in tl.static_range(0, NUM_SPLITS):
        v = tl.load(LSE_part_ptr + (s * Hq + pid_h) * seg_len + row)
        lse_max = tl.maximum(lse_max, v)
    w_sum = 0.0
    acc = tl.zeros([D], dtype=tl.float32)
    for s in tl.static_range(0, NUM_SPLITS):
        sh_idx = s * Hq + pid_h
        v = tl.load(LSE_part_ptr + sh_idx * seg_len + row)
        w = tl.math.exp2(v - lse_max)
        w_sum += w
        # Empty Split-K partitions only wrote the sentinel LSE.
        o_p = tl.load(O_part_ptr + (sh_idx * seg_len + row) * D + offs_d, mask=v > -1.0e29, other=0.0)
        acc += w * o_p
    scale = 1.0 / w_sum
    if HAS_SINKS:
        sink_val = tl.load(Sinks_ptr + pid_h)
        lse_nat = (lse_max + tl.math.log2(w_sum)) * 0.6931471805599453
        if HAS_LC:
            lse_nat += tl.load(LC_ptr + pid_h * qo_len_full + q_start + row)
        scale *= 1.0 / (1.0 + tl.exp(sink_val - lse_nat))
    v_sc = tl.load(V_scale_ptr + offs_d)
    out = (acc * scale * v_sc).to(tl.bfloat16)
    tl.store(O_ptr + row * stride_os + pid_h * stride_oh + offs_d, out)


@triton.jit
def _quant_q_per_token_lc_hnd_padded_kernel(
    Q_ptr,
    KM_ptr,
    Q_int8_ptr,
    Q_scale_ptr,
    LC_ptr,
    stride_qs,
    stride_qh,
    qo_len,
    qo_pad_len,
    sm_scale,
    HAS_LC: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
):
    h = tl.program_id(0)
    t = tl.program_id(1).to(tl.int64) * BT + tl.arange(0, BT)
    mask_pad = t < qo_pad_len
    mask = t < qo_len
    d = tl.arange(0, D)
    qf = tl.load(Q_ptr + t[:, None] * stride_qs + h * stride_qh + d[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
    if HAS_LC:
        km = tl.load(KM_ptr + d).to(tl.float32)
        lc = tl.sum(qf * km[None, :], axis=1) * sm_scale
        tl.store(LC_ptr + h * qo_len + t, lc, mask=mask)
    amax = tl.max(tl.abs(qf), axis=1)
    scale = tl.maximum(amax / 127.0, 1e-7)
    q_i8 = tl.where(mask[:, None], tl.extra.cuda.libdevice.rint(qf / scale[:, None]).to(tl.int8), 0)
    tl.store(Q_int8_ptr + (h * qo_pad_len + t[:, None]) * D + d[None, :], q_i8, mask=mask_pad[:, None])
    tl.store(Q_scale_ptr + h * qo_len + t, scale * (sm_scale * 1.4426950408889634), mask=mask)


@gluon.jit
def _gl_sage2_producer(
    q_desc,
    k_desc,
    v_desc,
    q_smem,
    k_smem,
    v_smem,
    q_ready,
    kv_ready,
    kv_empty,
    q_start,
    qo_pad_len,
    num_k_blks,
    BN: gl.constexpr,
    S: gl.constexpr,
    CLUSTER: gl.constexpr,
):
    M: gl.constexpr = 128 if CLUSTER else 64
    bm_id = gl.program_id(0)
    h_id = gl.program_id(1)
    q_row0 = h_id * qo_pad_len + q_start + bm_id * (3 * M)

    for c in gl.static_range(3):
        mbarrier.expect(q_ready.index(c), 64 * 128)  # 64 rows of INT8 per CTA
        tma_load(q_desc, [q_row0 + c * M, 0], q_ready.index(c), q_smem.index(c))

    for kb in range(num_k_blks):
        s = kb % S
        ph = ((kb // S) & 1) ^ 1
        # A single barrier tracks both transfers. Consumers release the slot after PV.
        mbarrier.wait(kv_empty.index(s), ph)
        if CLUSTER:
            mbarrier.expect(kv_ready.index(s), k_desc.block_type.nbytes + v_desc.block_type.nbytes, from_cta=0)
            tma_load(k_desc, [kb * BN, 0], kv_ready.index(s), k_smem.index(s), multicast=True)
            tma_load(v_desc, [0, kb * BN], kv_ready.index(s), v_smem.index(s), multicast=True)
        else:
            mbarrier.expect(kv_ready.index(s), k_desc.block_type.nbytes + v_desc.block_type.nbytes)
            tma_load(k_desc, [kb * BN, 0], kv_ready.index(s), k_smem.index(s))
            tma_load(v_desc, [0, kb * BN], kv_ready.index(s), v_smem.index(s))


@gluon.jit
def _pack_probability(p, M: gl.constexpr, BN: gl.constexpr, dot_a_layout: gl.constexpr):
    # Inverse map for the permuted V. Each lane already owns all four
    # probabilities needed in each group of 16, so no shuffles are needed.
    p = gl.reshape(p, (M, BN // 16, 2, 4, 2))
    p = gl.permute(p, (0, 1, 3, 2, 4))
    p = gl.reshape(p, (M, BN))
    return gl.convert_layout(p.to(gl.float8e4nv), dot_a_layout)


@gluon.jit
def _gl_sage2_consumer(
    Q_scale_ptr,
    K_scale_ptr,
    V_scale_ptr,
    LC_ptr,
    Sinks_ptr,
    Out_ptr,
    stride_os,
    stride_oh,
    q_smem,
    k_smem,
    v_smem,
    q_ready,
    kv_ready,
    kv_empty,
    q_start,
    seg_len,
    qo_len_full,
    kv_len,
    num_k_blks,
    HAS_SINKS: gl.constexpr,
    HAS_LC: gl.constexpr,
    CID: gl.constexpr,
    BN: gl.constexpr,
    S: gl.constexpr,
    CLUSTER: gl.constexpr,
):
    M: gl.constexpr = 128 if CLUSTER else 64
    bm_id = gl.program_id(0)
    h_id = gl.program_id(1)

    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 128, 32], cga_layout=[[1, 0]] if CLUSTER else [])
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma_layout, k_width=4)
    row_layout: gl.constexpr = gl.SliceLayout(1, mma_layout)
    col_layout: gl.constexpr = gl.SliceLayout(0, mma_layout)

    S_FP8_OFFSET: gl.constexpr = 8.8073549
    LN2: gl.constexpr = 0.6931471805599453

    local_m = bm_id * (3 * M) + CID * M + gl.arange(0, M, layout=row_layout)
    global_m = q_start + local_m
    m_mask = local_m < seg_len
    q_sc = gl.load(Q_scale_ptr + h_id * qo_len_full + global_m, mask=m_mask, other=0.0)

    q_tile = q_smem.index(CID)
    m_i = gl.full([M], -1.0e9, gl.float32, row_layout)
    l_i = gl.zeros([M], gl.float32, row_layout)
    acc_o = gl.zeros([M, 128], gl.float32, mma_layout)

    mbarrier.wait(q_ready.index(CID), 0)

    # Branchless full-block hot loop: kb = 0 .. num_k_blks - 2
    if _PREFETCH_K_SCALE:
        k_sc = gl.load(K_scale_ptr)
    for kb in range(num_k_blks - 1):
        s = kb % S
        ph = (kb // S) & 1

        if _PREFETCH_K_SCALE:
            sc = q_sc * k_sc
            k_sc = gl.load(K_scale_ptr + kb + 1)

        mbarrier.wait(kv_ready.index(s), ph)
        zero_i32 = gl.zeros([M, BN], gl.int32, mma_layout)
        qk = warpgroup_mma(q_tile, k_smem.index(s).permute((1, 0)), zero_i32, use_acc=False, is_async=False)

        if not _PREFETCH_K_SCALE:
            sc = q_sc * gl.load(K_scale_ptr + kb)
        mi = gl.max(qk, axis=1)
        m_cand = mi.to(gl.float32) * sc - S_FP8_OFFSET
        m_new = gl.maximum(m_i, m_cand)
        alpha = gl.exp2(m_i - m_new)
        nm = -12582912.0 * sc - m_new
        qk_f = (qk + 1262485504).to(gl.float32, bitcast=True)
        p = gl.exp2(qk_f * sc[:, None] + nm[:, None])
        l_i = l_i * alpha + gl.sum(p, axis=1)
        m_i = m_new
        p_f8 = _pack_probability(p, M, BN, dot_a_layout)

        zero_f32 = gl.zeros([M, 128], gl.float32, mma_layout)
        pv_blk = warpgroup_mma(
            p_f8,
            v_smem.index(s).permute((1, 0)),
            zero_f32,
            use_acc=False,
            max_num_imprecise_acc=BN,
            is_async=False,
        )
        mbarrier.arrive(kv_empty.index(s))
        acc_o = acc_o * alpha[:, None] + pv_blk

    # Last K-block with OOB masking
    kb_last = num_k_blks - 1
    s = kb_last % S
    ph = (kb_last // S) & 1
    if not _PREFETCH_K_SCALE:
        k_sc = gl.load(K_scale_ptr + kb_last)
    sc = q_sc * k_sc

    mbarrier.wait(kv_ready.index(s), ph)
    zero_i32 = gl.zeros([M, BN], gl.int32, mma_layout)
    qk = warpgroup_mma(q_tile, k_smem.index(s).permute((1, 0)), zero_i32, use_acc=False, is_async=False)

    offs_n = kb_last * BN + gl.arange(0, BN, layout=col_layout)
    s_last = gl.where((offs_n < kv_len)[None, :], qk.to(gl.float32) * sc[:, None], -1.0e9)
    m_cand = gl.max(s_last, axis=1) - S_FP8_OFFSET
    m_new = gl.maximum(m_i, m_cand)
    alpha = gl.exp2(m_i - m_new)
    p = gl.exp2(s_last - m_new[:, None])
    l_i = l_i * alpha + gl.sum(p, axis=1)
    m_i = m_new
    p_f8 = _pack_probability(p, M, BN, dot_a_layout)

    zero_f32 = gl.zeros([M, 128], gl.float32, mma_layout)
    pv_blk = warpgroup_mma(
        p_f8,
        v_smem.index(s).permute((1, 0)),
        zero_f32,
        use_acc=False,
        max_num_imprecise_acc=BN,
        is_async=False,
    )
    mbarrier.arrive(kv_empty.index(s))
    acc_o = acc_o * alpha[:, None] + pv_blk

    # Epilogue: fused Smooth-K LSE + Sink Sigmoid + V_scale + BF16 store
    inv_l = 1.0 / l_i
    if HAS_SINKS:
        sink_val = gl.load(Sinks_ptr + h_id)
        lse_nat = m_i * LN2 + gl.log(l_i)
        if HAS_LC:
            lse_nat = lse_nat + gl.load(LC_ptr + h_id * qo_len_full + global_m, mask=m_mask, other=0.0)
        row_scale = inv_l / (1.0 + gl.exp(sink_val - lse_nat))
    else:
        row_scale = inv_l

    v_sc = gl.load(V_scale_ptr + gl.arange(0, 128, layout=col_layout))
    out_val = (acc_o * row_scale[:, None] * v_sc[None, :]).to(gl.bfloat16)
    offs_d = gl.arange(0, 128, layout=col_layout)
    out_ptrs = Out_ptr + local_m[:, None] * stride_os + h_id * stride_oh + offs_d[None, :]
    gl.store(out_ptrs, out_val, mask=m_mask[:, None])


# Triton 3.9 emits a slower multicast loop when the sequence lengths are
# multiples of 16. Reuse the general code for both lengths and keep pointer alignment.
@gluon.jit(do_not_specialize_on_alignment=["qo_len_full", "kv_len"] if _TRITON_VERSION >= (3, 9) else None)
def _sage2_sm90_gluon_3cons_kernel(
    q_desc,
    k_desc,
    v_desc,
    Q_scale_ptr,
    K_scale_ptr,
    V_scale_ptr,
    LC_ptr,
    Sinks_ptr,
    Out_ptr,
    stride_os,
    stride_oh,
    q_start,
    seg_len,
    qo_len_full,
    qo_pad_len,
    kv_len,
    num_k_blks,
    HAS_SINKS: gl.constexpr,
    HAS_LC: gl.constexpr,
    BN: gl.constexpr,
    S: gl.constexpr,
    CLUSTER: gl.constexpr,
):
    M: gl.constexpr = 128 if CLUSTER else 64
    q_smem = gl.allocate_shared_memory(gl.int8, [3, M, 128], q_desc.layout)
    k_smem = gl.allocate_shared_memory(gl.int8, [S, BN, 128], k_desc.layout)
    v_smem = gl.allocate_shared_memory(gl.float8e4nv, [S, 128, BN], v_desc.layout)

    if CLUSTER:
        # WGMMA consumes private rows of Q but both CTAs read identical K/V.
        # Gluon doubles the count of a two_ctas barrier and routes all six
        # consumer arrivals to CTA 0 before it reuses that pipeline slot.
        q_ready = _allocate_mbarrier(batch=3)
        kv_ready = _allocate_mbarrier(batch=S)
        kv_empty = _allocate_mbarrier(batch=S, two_ctas=True)
    else:
        q_ready = gl.allocate_shared_memory(gl.int64, [3, 1], mbarrier.MBarrierLayout())
        kv_ready = gl.allocate_shared_memory(gl.int64, [S, 1], mbarrier.MBarrierLayout())
        kv_empty = gl.allocate_shared_memory(gl.int64, [S, 1], mbarrier.MBarrierLayout())

    for i in gl.static_range(3):
        mbarrier.init(q_ready.index(i), count=1)
    for i in gl.static_range(S):
        mbarrier.init(kv_ready.index(i), count=1)
        mbarrier.init(kv_empty.index(i), count=3)

    gl.warp_specialize(
        [
            (
                _gl_sage2_consumer,
                (
                    Q_scale_ptr,
                    K_scale_ptr,
                    V_scale_ptr,
                    LC_ptr,
                    Sinks_ptr,
                    Out_ptr,
                    stride_os,
                    stride_oh,
                    q_smem,
                    k_smem,
                    v_smem,
                    q_ready,
                    kv_ready,
                    kv_empty,
                    q_start,
                    seg_len,
                    qo_len_full,
                    kv_len,
                    num_k_blks,
                    HAS_SINKS,
                    HAS_LC,
                    0,
                    BN,
                    S,
                    CLUSTER,
                ),
            ),
            (
                _gl_sage2_consumer,
                (
                    Q_scale_ptr,
                    K_scale_ptr,
                    V_scale_ptr,
                    LC_ptr,
                    Sinks_ptr,
                    Out_ptr,
                    stride_os,
                    stride_oh,
                    q_smem,
                    k_smem,
                    v_smem,
                    q_ready,
                    kv_ready,
                    kv_empty,
                    q_start,
                    seg_len,
                    qo_len_full,
                    kv_len,
                    num_k_blks,
                    HAS_SINKS,
                    HAS_LC,
                    1,
                    BN,
                    S,
                    CLUSTER,
                ),
            ),
            (
                _gl_sage2_consumer,
                (
                    Q_scale_ptr,
                    K_scale_ptr,
                    V_scale_ptr,
                    LC_ptr,
                    Sinks_ptr,
                    Out_ptr,
                    stride_os,
                    stride_oh,
                    q_smem,
                    k_smem,
                    v_smem,
                    q_ready,
                    kv_ready,
                    kv_empty,
                    q_start,
                    seg_len,
                    qo_len_full,
                    kv_len,
                    num_k_blks,
                    HAS_SINKS,
                    HAS_LC,
                    2,
                    BN,
                    S,
                    CLUSTER,
                ),
            ),
            (_gl_sage2_producer, (q_desc, k_desc, v_desc, q_smem, k_smem, v_smem, q_ready, kv_ready, kv_empty, q_start, qo_pad_len, num_k_blks, BN, S, CLUSTER)),
        ],
        [4, 4, 1],
        [160, 160, 24],
    )


def prepare(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: float,
    sinks: torch.Tensor,
    *,
    km: torch.Tensor | None = None,
) -> dict:
    """Zero-copy fused Triton preparation for Hopper SM90 Gluon (BM=192, BN=128)."""
    assert q.ndim == 4 and q.size(0) == 1 and k.size(2) == 1 and q.size(3) == 128
    qo_len = q.size(1)
    kv_len = k.size(1)
    Hq = q.size(2)
    device = q.device

    # Centering K changes the logits relative to the sink. Save dot(Q, mean(K))
    # in natural units for the epilogue, independently of the log2 softmax.
    if km is None:
        km = k.mean(dim=1, keepdim=True)
    qo_pad_len = ((qo_len + 191) // 192) * 192
    q_int8 = torch.empty((Hq, qo_pad_len, 128), dtype=torch.int8, device=device)
    q_scale = torch.empty((Hq, qo_len), dtype=torch.float32, device=device)
    lc = torch.empty((Hq, qo_len), dtype=torch.float32, device=device)
    _quant_q_per_token_lc_hnd_padded_kernel[(Hq, triton.cdiv(qo_pad_len, 64))](
        q,
        km,
        q_int8,
        q_scale,
        lc,
        q.stride(1),
        q.stride(2),
        qo_len,
        qo_pad_len,
        float(sm_scale),
        HAS_LC=True,
        D=128,
        BT=64,
        num_warps=4,
    )

    kv_pad_len = ((kv_len + 127) // 128) * 128
    num_k_blks = kv_pad_len // 128
    k_int8 = torch.empty((kv_pad_len, 128), dtype=torch.int8, device=device)
    if kv_pad_len > kv_len:
        k_int8[kv_len:].zero_()
    k_scale = torch.empty((num_k_blks,), dtype=torch.float32, device=device)
    _quant_k_per_block_kernel[(num_k_blks,)](
        k,
        km,
        k_int8,
        k_scale,
        k.stride(1),
        kv_len,
        BLKK=128,
        D=128,
        num_warps=4,
    )

    v_scale = (v[0, :, 0, :].abs().amax(dim=0).float() / 448.0).clamp_min(1e-7).contiguous()
    v_fp8 = torch.empty((128, kv_pad_len), dtype=torch.float8_e4m3fn, device=device)
    _quant_v_per_channel_fp8_kernel[(triton.cdiv(kv_pad_len, 64),)](
        v,
        v_scale,
        v_fp8,
        v.stride(1),
        kv_len,
        kv_pad_len,
        BT=64,
        D=128,
        num_warps=4,
    )

    sinks_f32 = sinks.float().contiguous()
    return {
        "q_int8": q_int8,
        "q_scale": q_scale,
        "k_int8": k_int8,
        "k_scale": k_scale,
        "v_fp8": v_fp8,
        "v_scale": v_scale,
        "lse_correction": lc,
        "sinks_f32": sinks_f32,
        "qo_len": qo_len,
        "qo_pad_len": qo_pad_len,
        "kv_len": kv_len,
        "kv_pad_len": kv_pad_len,
        "num_k_blks": num_k_blks,
        "Hq": Hq,
    }


def launch_slice(
    state: dict,
    out_slice: torch.Tensor,
    start: int,
    end: int,
    *,
    cluster: bool | None = _CLUSTER_OVERRIDE,
) -> None:
    """Launch Gluon 3-WG BM=192 Sage2 kernel on Q slice [start, end) + Split-K tail wave."""
    q_int8 = state["q_int8"]
    q_scale = state["q_scale"]
    k_int8 = state["k_int8"]
    k_scale = state["k_scale"]
    v_fp8 = state["v_fp8"]
    v_scale = state["v_scale"]
    lc = state["lse_correction"]
    sinks_f32 = state["sinks_f32"]
    qo_len_full = state["qo_len"]
    qo_pad_len = state["qo_pad_len"]
    kv_len = state["kv_len"]
    num_k_blks = state["num_k_blks"]
    Hq = state["Hq"]

    out_3d = out_slice[0]  # [end - start, Hq, 128]

    # 66 Q192 blocks x 8 heads = 4 waves on 132 SMs.
    chunk_q = 12672
    assert start % 192 == 0 and 0 <= start < end <= qo_len_full
    assert out_slice.shape == (1, end - start, Hq, 128)
    lay = gl.NVMMASharedLayout.get_default_for
    # A WaveBalance helper gets only a Q prefix but still scans all valid K/V rows.
    if cluster is None:
        cluster = _TRITON_VERSION >= (3, 9) and kv_len >= _CLUSTER_MIN_TOKENS
    elif cluster and _TRITON_VERSION < (3, 9):
        raise RuntimeError("Sage2 SM90 cluster multicast requires Triton 3.9 or later")

    def descriptors(paired):
        rows = 128 if paired else 64
        q_cga = [[1, 0]] if paired else []
        kv_cga = [[0, 0]] if paired else []
        return (
            GlTD.from_tensor(q_int8.view(Hq * qo_pad_len, 128), [rows, 128], lay([rows, 128], gl.int8, cga_layout=q_cga)),
            GlTD.from_tensor(k_int8, [128, 128], lay([128, 128], gl.int8, cga_layout=kv_cga)),
            GlTD.from_tensor(v_fp8, [128, 128], lay([128, 128], gl.float8e4nv, cga_layout=kv_cga)),
        )

    descs = {}
    single_stages = 3 if _TRITON_VERSION >= (3, 9) else 5

    # Anchor the Split-K tail to the original sequence. Recomputing it
    # from end - start after a prefix transfer changes reduction order
    # when an odd number of waves is sent to a helper.
    blocks = triton.cdiv(end, 192)
    tail_blocks = (blocks % 33) % 16
    splitk_start = end
    if 1 <= tail_blocks <= 4:
        splitk_start = max(start, (blocks - tail_blocks) * 192)

    def _launch_main(t0: int, t1: int):
        seg = t1 - t0
        o_sub = out_3d[t0 - start : t1 - start]
        # Use one CTA for an odd final batch, including transferred prefixes.
        # This preserves the original 192-row padding and Split-K boundaries.
        tiles = triton.cdiv(seg, 192)
        paired = cluster and tiles % 2 == 0
        if paired not in descs:
            descs[paired] = descriptors(paired)
        q_desc, k_desc, v_desc = descs[paired]
        ctas = 2 if paired else 1
        grid = (tiles // ctas, Hq)
        _sage2_sm90_gluon_3cons_kernel[grid](
            q_desc,
            k_desc,
            v_desc,
            q_scale,
            k_scale,
            v_scale,
            lc,
            sinks_f32,
            o_sub,
            o_sub.stride(0),
            o_sub.stride(1),
            t0,
            seg,
            qo_len_full,
            qo_pad_len,
            kv_len,
            num_k_blks,
            HAS_SINKS=True,
            HAS_LC=True,
            BN=128,
            S=4 if paired else single_stages,
            CLUSTER=paired,
            num_ctas=ctas,
            num_warps=4,
        )

    for t0 in range(start, splitk_start, chunk_q):
        _launch_main(t0, min(t0 + chunk_q, splitk_start))

    if splitk_start < end:
        seg = end - splitk_start
        o_sub = out_3d[splitk_start - start :]
        splitk_splits = min(16, 396 // (triton.cdiv(seg, 64) * Hq))
        o_part_v = torch.empty((splitk_splits, Hq, seg, 128), dtype=torch.float32, device=q_int8.device)
        lse_part_v = torch.empty((splitk_splits, Hq, seg), dtype=torch.float32, device=q_int8.device)
        # Reuse C7514-fixed standard Triton Split-K kernel on padded q_int8 slice
        qd_std = StdTD.from_tensor(q_int8, [1, 64, 128])
        kd_std = StdTD.from_tensor(k_int8[:kv_len], [128, 128])
        vd_std = StdTD.from_tensor(v_fp8, [128, 128])
        _sage2_sm90_triton_splitk_kernel[(triton.cdiv(seg, 64), Hq, splitk_splits)](
            qd_std,
            kd_std,
            vd_std,
            o_part_v,
            lse_part_v,
            q_scale,
            k_scale,
            splitk_start,
            seg,
            qo_len_full,
            kv_len,
            splitk_splits,
            Hq=Hq,
            BM=64,
            BN=128,
            D=128,
            NUM_STAGES=2,
            num_warps=4,
            num_stages=2,
            maxnreg=168,
        )
        _sage2_triton_splitk_combine_kernel[(seg, Hq)](
            o_part_v,
            lse_part_v,
            v_scale,
            lc,
            sinks_f32,
            o_sub,
            splitk_start,
            seg,
            qo_len_full,
            o_sub.stride(0),
            o_sub.stride(1),
            Hq=Hq,
            NUM_SPLITS=splitk_splits,
            HAS_SINKS=True,
            HAS_LC=True,
            D=128,
            num_warps=4,
        )
