# SPDX-License-Identifier: Apache-2.0
# SageAttention copyright 2024 Jintao Zhang, Haofeng Huang
# Adapted from SageAttention-gemini (sageattention/triton/
# attn_qk_int8_sv_f8_sm90_gluon.py and attn_qk_int8_sv_f8_sm90.py).
"""Block-sparse Sage2 for SM90. Each CTA follows one compact list of KV tiles."""

from __future__ import annotations

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import mbarrier, warpgroup_mma
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from ..compat.gluon import tma_load
from ..sage_attn2.sm90 import _PREFETCH_K_SCALE, _pack_probability


@gluon.jit
def _sparse_producer(q_desc, k_desc, v_desc, q_smem, k_smem, v_smem, q_ready, kv_ready, kv_empty, block_ids, q_pad, keep, STAGES: gl.constexpr):
    # Heads are contiguous in the quantized Q buffer and in the block table.
    tile = gl.program_id(1) * (q_pad // 192) + gl.program_id(0)
    ids = block_ids + tile * keep
    for group in gl.static_range(3):
        mbarrier.expect(q_ready.index(group), q_desc.block_type.nbytes)
        tma_load(q_desc, [tile * 192 + group * 64, 0], q_ready.index(group), q_smem.index(group))

    for i in range(keep):
        # Pipeline phases follow the compact list, not the original sequence positions.
        col = gl.load(ids + i).to(gl.int32) * 128
        slot = i % STAGES
        mbarrier.wait(kv_empty.index(slot), ((i // STAGES) & 1) ^ 1)
        mbarrier.expect(kv_ready.index(slot), k_desc.block_type.nbytes + v_desc.block_type.nbytes)
        tma_load(k_desc, [col, 0], kv_ready.index(slot), k_smem.index(slot))
        tma_load(v_desc, [0, col], kv_ready.index(slot), v_smem.index(slot))


@gluon.jit
def _sparse_consumer(
    Q_scale_ptr,
    scales,
    correction,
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
    length,
    q_pad,
    keep,
    S: gl.constexpr,
    CID: gl.constexpr,
):
    M: gl.constexpr = 64
    BN: gl.constexpr = 128
    bm_id = gl.program_id(0)
    h_id = gl.program_id(1)

    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 128, 32])
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma_layout, k_width=4)
    row_layout: gl.constexpr = gl.SliceLayout(1, mma_layout)
    col_layout: gl.constexpr = gl.SliceLayout(0, mma_layout)

    S_FP8_OFFSET: gl.constexpr = 8.8073549
    LN2: gl.constexpr = 0.6931471805599453

    local_m = bm_id * (3 * M) + CID * M + gl.arange(0, M, layout=row_layout)
    m_mask = local_m < length
    q_sc = gl.load(Q_scale_ptr + h_id * length + local_m, mask=m_mask, other=0.0)

    q_tile = q_smem.index(CID)
    m_i = gl.full([M], -1.0e9, gl.float32, row_layout)
    l_i = gl.zeros([M], gl.float32, row_layout)
    acc_o = gl.zeros([M, 128], gl.float32, mma_layout)

    mbarrier.wait(q_ready.index(CID), 0)

    # Scales are gathered once outside the three consumer groups. This
    # removes the dependent (index -> scale) global load in the hot loop.
    K_scale_ptr = scales + (h_id * (q_pad // 192) + bm_id) * keep
    # IDs are sorted by physical tile. At the transition to conditioning,
    # shifting the running base-2 maximum scales the previous numerator and
    # denominator together. The sink remains in the original logit units.
    correction_base = correction + (h_id * (q_pad // 192) + bm_id) * 2
    boundary = gl.load(correction_base).to(gl.int32)
    bias = gl.load(correction_base + 1)
    if _PREFETCH_K_SCALE:
        k_sc = gl.load(K_scale_ptr)
    for kb in range(keep - 1):
        s = kb % S
        ph = (kb // S) & 1
        if _PREFETCH_K_SCALE:
            sc = q_sc * k_sc
            k_sc = gl.load(K_scale_ptr + kb + 1)
        else:
            sc = q_sc * gl.load(K_scale_ptr + kb)

        mbarrier.wait(kv_ready.index(s), ph)
        zero_i32 = gl.zeros([M, BN], gl.int32, mma_layout)
        qk = warpgroup_mma(q_tile, k_smem.index(s).permute((1, 0)), zero_i32, use_acc=False, is_async=False)

        mi = gl.max(qk, axis=1)
        m_cand = mi.to(gl.float32) * sc - S_FP8_OFFSET
        m_i += gl.where(kb == boundary, bias, 0.0)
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

    # The sorted selection always ends in the final physical KV tile.
    # Only this iteration may contain padding, even at keep == 1.
    s = (keep - 1) % S
    ph = ((keep - 1) // S) & 1
    if not _PREFETCH_K_SCALE:
        k_sc = gl.load(K_scale_ptr + keep - 1)
    sc = q_sc * k_sc
    mbarrier.wait(kv_ready.index(s), ph)
    zero_i32 = gl.zeros([M, BN], gl.int32, mma_layout)
    qk = warpgroup_mma(q_tile, k_smem.index(s).permute((1, 0)), zero_i32, use_acc=False, is_async=False)

    offs_n = ((length - 1) // BN) * BN + gl.arange(0, BN, layout=col_layout)
    s_last = gl.where((offs_n < length)[None, :], qk.to(gl.float32) * sc[:, None], -1.0e9)
    m_i += gl.where(keep - 1 == boundary, bias, 0.0)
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
    sink_val = gl.load(Sinks_ptr + h_id)
    lse_nat = m_i * LN2 + gl.log(l_i)
    lse_nat += gl.load(LC_ptr + h_id * length + local_m, mask=m_mask, other=0.0)
    row_scale = inv_l / (1.0 + gl.exp(sink_val - lse_nat))

    v_sc = gl.load(V_scale_ptr + gl.arange(0, 128, layout=col_layout))
    out_val = (acc_o * row_scale[:, None] * v_sc[None, :]).to(gl.bfloat16)
    offs_d = gl.arange(0, 128, layout=col_layout)
    out_ptrs = Out_ptr + local_m[:, None] * stride_os + h_id * stride_oh + offs_d[None, :]
    gl.store(out_ptrs, out_val, mask=m_mask[:, None])


@gluon.jit
def _sage2_sparse_sm90(
    q_desc,
    k_desc,
    v_desc,
    ids,
    q_scale,
    scales,
    correction,
    v_scale,
    lc,
    sinks,
    out,
    stride_os,
    stride_oh,
    length,
    q_pad,
    keep,
    S: gl.constexpr,
):
    q_smem = gl.allocate_shared_memory(gl.int8, [3, 64, 128], q_desc.layout)
    k_smem = gl.allocate_shared_memory(gl.int8, [S, 128, 128], k_desc.layout)
    v_smem = gl.allocate_shared_memory(gl.float8e4nv, [S, 128, 128], v_desc.layout)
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
            (_sparse_consumer, (q_scale, scales, correction, v_scale, lc, sinks, out, stride_os, stride_oh, q_smem, k_smem, v_smem, q_ready, kv_ready, kv_empty, length, q_pad, keep, S, 0)),
            (_sparse_consumer, (q_scale, scales, correction, v_scale, lc, sinks, out, stride_os, stride_oh, q_smem, k_smem, v_smem, q_ready, kv_ready, kv_empty, length, q_pad, keep, S, 1)),
            (_sparse_consumer, (q_scale, scales, correction, v_scale, lc, sinks, out, stride_os, stride_oh, q_smem, k_smem, v_smem, q_ready, kv_ready, kv_empty, length, q_pad, keep, S, 2)),
            (_sparse_producer, (q_desc, k_desc, v_desc, q_smem, k_smem, v_smem, q_ready, kv_ready, kv_empty, ids, q_pad, keep, S)),
        ],
        [4, 4, 1],
        [160, 160, 24],
    )


# Keep more requests in flight with Triton 3.9's producer scheduling.
_STAGES = 6 if tuple(map(int, triton.__version__.split(".")[:2])) >= (3, 9) else 4


def launch_sparse(state: dict, ids: torch.Tensor, out: torch.Tensor, scales: torch.Tensor, correction: torch.Tensor) -> None:
    """Launch directly over selected blocks, without materializing per-token masks."""
    heads, tiles, keep = ids.shape
    q_pad = state["qo_pad_len"]
    layout = gl.NVMMASharedLayout.get_default_for
    q = TensorDescriptor.from_tensor(state["q_int8"].view(-1, 128), [64, 128], layout([64, 128], gl.int8))
    k = TensorDescriptor.from_tensor(state["k_int8"], [128, 128], layout([128, 128], gl.int8))
    v = TensorDescriptor.from_tensor(state["v_fp8"], [128, 128], layout([128, 128], gl.float8e4nv))
    _sage2_sparse_sm90[(tiles, heads)](
        q,
        k,
        v,
        ids,
        state["q_scale"],
        scales,
        correction,
        state["v_scale"],
        state["lse_correction"],
        state["sinks_f32"],
        out,
        out.stride(0),
        out.stride(1),
        state["qo_len"],
        q_pad,
        keep,
        S=_STAGES,
        num_warps=4,
    )
