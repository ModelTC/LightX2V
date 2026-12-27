# SPDX-License-Identifier: Apache-2.0
"""Fixed-budget block selection for SM90 sparse Sage2, after MAGI-2's SP exchange."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _pool(
    X,
    Center,
    Means,
    Energy,
    MeanEnergy,
    n,
    stride_seq,
    stride_head,
    BLOCK: tl.constexpr,
    CENTER: tl.constexpr,
):
    # One program per (head, block). Both 192-row Q and 128-row K tiles
    # are integer multiples of 64. Padding must not dilute the last mean.
    block = tl.program_id(0)
    head = tl.program_id(1)
    row = head * tl.num_programs(0) + block
    d = tl.arange(0, 128)
    start = block * BLOCK
    total = tl.zeros((128,), tl.float32)
    squares = tl.zeros((128,), tl.float32)
    if CENTER:
        center = tl.load(Center + d).to(tl.float32)
    for i in tl.static_range(BLOCK // 64):
        t = start + i * 64 + tl.arange(0, 64)
        x = tl.load(X + t[:, None] * stride_seq + head * stride_head + d[None, :], mask=t[:, None] < n, other=0.0).to(tl.float32)
        if CENTER:
            x = tl.where(t[:, None] < n, x - center[None, :], 0.0)
        total += tl.sum(x, axis=0)
        squares += tl.sum(x * x, axis=0)
    count = tl.minimum(BLOCK, n - start)
    mean = total / count
    tl.store(Means + row * 128 + d, mean)
    tl.store(Energy + row, tl.sum(squares, axis=0) / count)
    tl.store(MeanEnergy + row, tl.sum(mean * mean, axis=0))


@triton.jit
def _select(
    Dots,
    QEnergy,
    QMeanEnergy,
    KEnergy,
    KMeanEnergy,
    Indices,
    q_blocks,
    k_blocks,
    keep,
    scale,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, WIDTH)
    valid = col < k_blocks
    dot = tl.load(Dots + row * k_blocks + col, mask=valid, other=0).to(tl.float32)
    q2 = tl.load(QEnergy + row)
    qm2 = tl.load(QMeanEnergy + row)
    k2 = tl.load(KEnergy + col, mask=valid, other=0.0)
    km2 = tl.load(KMeanEnergy + col, mask=valid, other=0.0)

    # ||mean(x)||^2 / mean(||x||^2) measures within-block coherence. For
    # equal-length vectors this is exactly mean pairwise cosine similarity.
    # Under isotropic within-block variation, Var(q.k) is approximated by
    # (E||q||^2 E||k||^2 - ||mean(q)||^2 ||mean(k)||^2) / head_dim.
    # Rank by the Gaussian log-mass estimate. Incoherent blocks receive a
    # variance bonus without forcing the selector to exceed its budget.
    var = tl.maximum(q2 * k2 - qm2 * km2, 0.0) * (1.0 / 128.0)
    score = dot * scale + 0.5 * (scale * scale) * var

    # Map finite FP16 values to monotone 16-bit integers. The reserved
    # priorities fit above +65504. Break ties by ascending original index.
    bounded = tl.maximum(-65504.0, tl.minimum(65504.0, score))
    bits = bounded.to(tl.float16).to(tl.int16, bitcast=True).to(tl.int32)
    key = tl.where(bits < 0, 32767 - (bits & 32767), 32768 + bits)
    first = ((row % q_blocks) * 192) // 128
    # MAGI-2 puts audio and text after video. Protect a small suffix even
    # when a pooled video score dominates. Always keep the partial K tile.
    suffix = tl.minimum((k_blocks + 127) // 128, keep // 4)
    key = tl.where(col >= k_blocks - suffix, 65531, key)
    key = tl.where(col == 0, 65532, key)
    key = tl.where((col == first) | (col == first + 1), 65533, key)
    key = tl.where(col == k_blocks - 1, 65535, key)
    key = tl.where(valid, key, -1)

    # Find the keep-th largest integer key in registers. Compact in sequence
    # order so the attention kernel only needs to mask its last K iteration.
    pivot = 0
    for step in tl.static_range(16):
        candidate = pivot | (1 << (15 - step))
        count = tl.sum((key >= candidate).to(tl.int32), axis=0)
        pivot = tl.where(count >= keep, candidate, pivot)
    above = key > pivot
    ties = key == pivot
    needed = keep - tl.sum(above.to(tl.int32), axis=0)
    selected = above | (ties & (tl.cumsum(ties.to(tl.int32), axis=0) <= needed))
    pos = tl.cumsum(selected.to(tl.int32), axis=0) - 1
    tl.store(Indices + row * keep + pos, col, mask=selected)


def _pool_blocks(x: torch.Tensor, block: int, center: torch.Tensor | None = None):
    _, n, heads, _ = x.shape
    blocks = triton.cdiv(n, block)
    means = x.new_empty((heads * blocks, 128))
    energy = x.new_empty((heads * blocks,), dtype=torch.float32)
    mean_energy = torch.empty_like(energy)
    _pool[(blocks, heads)](x, center, means, energy, mean_energy, n, x.stride(1), x.stride(2), BLOCK=block, CENTER=center is not None, num_warps=4)
    return means, energy, mean_energy


def select_blocks(
    q: torch.Tensor,
    k: torch.Tensor,
    sparsity: float = 0.8,
    *,
    sm_scale: float | None = None,
    km: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return ascending int32 indices [heads, ceil(Q/192), keep] for unpadded Q/K.

    The block budget rounds up so the actual skipped fraction never exceeds
    the requested sparsity. Pass the Smooth-K mean to avoid reducing K twice.
    """
    if not 0.0 <= sparsity < 1.0:
        raise ValueError("sparsity must be in [0, 1)")
    if q.ndim != 4 or k.ndim != 4 or q.shape[0] != 1 or k.shape[0] != 1 or q.shape[-1] != 128 or k.shape[2:] != (1, 128):
        raise ValueError("Expected Q [1, N, H, 128] and K [1, M, 1, 128]")
    if not q.shape[1] or not k.shape[1] or q.stride(-1) != 1 or k.stride(-1) != 1 or q.device != k.device or q.dtype != k.dtype:
        raise ValueError("Q and K must be nonempty and share dtype and device with contiguous head dimensions")
    heads = q.shape[2]
    nq = triton.cdiv(q.shape[1], 192)
    nk = triton.cdiv(k.shape[1], 128)
    keep = max(1, nk - math.floor(nk * sparsity))
    if keep == nk:
        return torch.arange(nk, dtype=torch.int32, device=q.device).expand(heads, nq, nk).contiguous()
    if km is None:
        km = k.mean(dim=1, keepdim=True)
    elif km.numel() != 128 or km.device != k.device or not km.is_contiguous():
        raise ValueError("Smooth-K center must contain 128 contiguous elements on the K device")
    scale = 128**-0.5 if sm_scale is None else float(sm_scale)

    qm, qe, qm2 = _pool_blocks(q, 192)
    km, ke, km2 = _pool_blocks(k, 128, km)
    # Shared KV permits a single GEMM over the flattened query heads.
    dots = torch.mm(qm, km.T)
    ids = torch.empty((heads, nq, keep), dtype=torch.int32, device=q.device)
    width = triton.next_power_of_2(nk)
    _select[(heads * nq,)](dots, qe, qm2, ke, km2, ids, nq, nk, keep, scale, WIDTH=width, num_warps=8 if width >= 4096 else 4)
    return ids
