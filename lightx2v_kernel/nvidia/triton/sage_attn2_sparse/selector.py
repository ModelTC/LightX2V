# SPDX-License-Identifier: Apache-2.0
"""Fixed-budget block selection for MAGI-2 after the sequence-to-head exchange."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

# The selector handles at most 8192 tiles of 128 KV tokens.
MAX_KV_TOKENS = 8192 * 128


def _budget(nk: int, sparsity: float) -> int:
    if not 0.0 <= sparsity < 1.0:
        raise ValueError("sparsity must be in [0, 1)")
    return max(1, nk - math.floor(nk * sparsity))


def protected_blocks(lengths: tuple[int, ...], sparsity: float, device: torch.device) -> torch.Tensor:
    """Build one request-local KV mask from unpadded [video, audio, text, *references] lengths."""
    total = sum(lengths)
    if len(lengths) < 3 or min(lengths) < 0 or total == 0:
        raise ValueError("Expected nonnegative video, audio, text and optional reference lengths")
    if total > MAX_KV_TOKENS:
        raise ValueError(f"Sparse Sage2 supports up to {MAX_KV_TOKENS} KV tokens, got {total}")
    video, audio, text, *refs = lengths
    nk = triton.cdiv(total, 128)
    keep = _budget(nk, sparsity)
    # The attention epilogue masks only the final physical tile, so it must
    # always win. Prefer text and audio even when a tile straddles a boundary.
    selected = {nk - 1} if video < total else set()

    def cover(start, size, *, reference=False, reserve=0):
        if not size:
            return
        first = start // 128
        end = triton.cdiv(start + size, 128)
        available = [i for i in range(first, end) if i not in selected]
        count = min(len(available), max(0, keep - len(selected) - reserve))
        if reference:
            # Count already protected tiles at shared boundaries only once.
            anchors = _budget(end - first, sparsity)
            count = min(count, max(0, anchors - (end - first - len(available))))
        if count == 1:
            selected.add(available[len(available) // 2])
        elif count > 1:
            for i in range(count):
                selected.add(available[round(i * (len(available) - 1) / (count - 1))])

    cover(video + audio, text)
    cover(video, audio)
    # Pinning a long reference in full can crowd out the generated video.
    # Reserve evenly spread anchors for each asset at the global keep rate.
    # The remaining reference tiles still compete on score with the video.
    start = video + audio + text
    spans = []
    for length in refs:
        if length:
            spans.append((length, start))
        start += length
    # When even one anchor per asset cannot fit, cover short assets first.
    for index, (length, start) in enumerate(sorted(spans)):
        cover(start, length, reference=True, reserve=min(len(spans) - index - 1, max(0, keep - len(selected) - 1)))

    mask = [False] * nk
    for i in selected:
        mask[i] = True
    return torch.tensor(mask, dtype=torch.bool, device=device)


@triton.jit
def _pool_quant(
    X,
    Center,
    Means,
    Quant,
    Scales,
    Correction,
    n,
    padded,
    stride_seq,
    stride_head,
    sm_scale,
    Q: tl.constexpr,
    B: tl.constexpr,
):
    # Q uses one query per scale, K uses one scale per physical KV block.
    head = tl.program_id(1)
    block = tl.program_id(0)
    t = block * B + tl.arange(0, B)
    d = tl.arange(0, 128)
    valid = t < n
    x = tl.load(X + t[:, None] * stride_seq + head * stride_head + d[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    center = tl.load(Center + d).to(tl.float32)
    if not Q:
        x = tl.where(valid[:, None], x - center[None, :], 0.0)
    mean = tl.sum(x, axis=0) / tl.maximum(1, tl.minimum(B, n - block * B))
    tl.store(Means + (head * tl.num_programs(0) + block) * 128 + d, mean)
    if Quant is not None:
        if Q:
            lc = tl.sum(x * center[None, :], axis=1) * sm_scale
            tl.store(Correction + head * n + t, lc, mask=valid)
            scale = tl.maximum(tl.max(tl.abs(x), axis=1) / 127.0, 1e-7)
            tl.store(Scales + head * n + t, scale * (sm_scale * 1.4426950408889634), mask=valid)
            q = tl.extra.cuda.libdevice.rint(x / scale[:, None]).to(tl.int8)
        else:
            scale = tl.maximum(tl.max(tl.abs(x)) / 127.0, 1e-7)
            tl.store(Scales + block, scale)
            q = tl.extra.cuda.libdevice.rint(x / scale).to(tl.int8)
        tl.store(Quant + (head * padded + t[:, None]) * 128 + d[None, :], q)


def _pool(x, center, is_q, scale, quantize):
    _, n, heads, _ = x.shape
    block = 64 if is_q else 128
    padded = triton.cdiv(n, 192) * 192 if is_q else triton.cdiv(n, 128) * 128
    blocks = padded // block
    means = x.new_empty((heads * blocks, 128))
    quant = scales = lc = None
    if quantize:
        quant = x.new_empty((heads, padded, 128) if is_q else (padded, 128), dtype=torch.int8)
        scales = x.new_empty((heads, n) if is_q else (blocks,), dtype=torch.float32)
        if is_q:
            lc = torch.empty_like(scales)
    _pool_quant[(blocks, heads)](x, center, means, quant, scales, lc, n, padded, x.stride(1), x.stride(2), scale, Q=is_q, B=block, num_warps=4)
    return means, quant, scales, lc


@triton.jit
def _select(
    Dots,
    Protected,
    Correction,
    Indices,
    KScale,
    Scales,
    start,
    q_len,
    q_blocks,
    k_blocks,
    stride,
    keep,
    scale,
    WIDTH: tl.constexpr,
):
    local_row = tl.program_id(0)
    row = start + local_row
    col = tl.arange(0, WIDTH)
    valid = col < k_blocks
    q_start = row % q_blocks * 192
    base = Dots + (local_row * 3) * stride
    score = tl.full((WIDTH,), 0.0, tl.float32)
    for i in tl.static_range(3):
        logits = tl.load(base + i * stride + col, mask=valid, other=-float("inf")).to(tl.float32) * scale
        # Each of the three 64-query consumer groups contributes its own
        # approximate attention distribution, weighted by its valid rows.
        weight = tl.exp2((logits - tl.max(logits, 0)) * 1.4426950408889634)
        count = tl.minimum(64, tl.maximum(0, q_len - q_start - i * 64))
        score += weight * (count / tl.sum(weight, 0))

    # Scores are in [0, 192]. Positive FP16 bit patterns sort as integers,
    # leaving higher keys for protected, local and final physical tiles.
    key = score.to(tl.float16).to(tl.int16, bitcast=True).to(tl.int32)
    first = q_start // 128
    key = tl.where(col == 0, 65532, key)
    key = tl.where((col == first) | (col == first + 1), 65533, key)
    if Protected is not None:
        priority = tl.load(Protected + col, mask=valid, other=False)
        key = tl.where(priority, 65534, key)
    key = tl.where(col == k_blocks - 1, 65535, key)
    key = tl.where(valid, key, -1)
    # Two radix histograms find the exact keep-th largest key. Invalid
    # entries go to bin zero and cannot move the threshold below zero.
    high = tl.maximum(key, 0) >> 8
    counts = tl.histogram(high, 256)
    suffix = tl.cumsum(counts, axis=0, reverse=True)
    bucket = tl.sum((suffix >= keep).to(tl.int32), axis=0) - 1
    remaining = keep - tl.sum((high > bucket).to(tl.int32), 0)
    lows = tl.histogram(tl.where(valid & (high == bucket), key & 255, 0), 256)
    tail = tl.cumsum(lows, axis=0, reverse=True)
    pivot = (bucket << 8) + tl.sum((tail >= remaining).to(tl.int32), axis=0) - 1
    # Stable ties and ascending compaction keep the partial KV tile last.
    above = key > pivot
    ties = key == pivot
    needed = keep - tl.sum(above.to(tl.int32), axis=0)
    # Count winners and ties in the upper and lower half of a single
    # prefix scan. The 8192-tile limit leaves both halves well within range.
    prefix = tl.cumsum(tl.where(above, 65536, ties.to(tl.int32)), 0)
    tied = prefix & 65535
    selected = above | (ties & (tied <= needed))
    if Correction is not None:
        # Conditioning is protected more heavily than video. Estimate the
        # missing video softmax mass and rescale only that prefix, once.
        # Its boundary in the compact table differs for each query tile.
        if Protected is not None:
            cutoff = tl.min(tl.where(priority, col, k_blocks), 0)
            video = (col < cutoff) & valid
            prior = tl.where(video, score, 0.0)
            full = tl.sum(prior, 0)
            part = tl.sum(tl.where(selected, prior, 0.0), 0)
            cnt = tl.sum((selected & video).to(tl.int32), 0)
            adjustment = tl.log2(tl.maximum(full, 1.0e-12) / tl.maximum(part, 1.0e-12))
        else:
            cnt = 0
            adjustment = 0.0
        tl.store(Correction + row * 2, cnt)
        tl.store(Correction + row * 2 + 1, adjustment)
    pos = (prefix >> 16) + tl.minimum(tied, needed) - 1
    tl.store(Indices + row * keep + pos, col, mask=selected)
    if Scales is not None:
        kscale = tl.load(KScale + col, mask=selected, other=0.0)
        tl.store(Scales + row * keep + pos, kscale, mask=selected)


def _rank(qm, km, heads, length, sparsity, scale, protected, k_scale=None):
    nq = triton.cdiv(length, 192)
    nk = km.size(0)
    keep = _budget(nk, sparsity)
    if protected is not None and (protected.shape != (nk,) or protected.device != qm.device or protected.dtype != torch.bool or not protected.is_contiguous()):
        raise ValueError("Expected a contiguous bool mask on the Q device with one entry per KV tile")
    # The fused attention path supports up to 8192 KV tiles. Retain int32
    # for the standalone selector and gather K scales only for attention.
    rows = heads * nq
    ids = qm.new_empty((heads, nq, keep), dtype=torch.int16 if k_scale is not None else torch.int32)
    scales = torch.empty_like(ids, dtype=torch.float32) if k_scale is not None else None
    correction = qm.new_empty((rows, 2), dtype=torch.float32) if k_scale is not None else None
    width = triton.next_power_of_2(nk)
    # Stream the three group scores through one bounded GEMM workspace.
    stride = triton.cdiv(nk, 16) * 16
    # Align wide GEMMs to tensor core tile boundaries. For small matrices
    # the extra padding kernel costs more than the unaligned tail.
    if nk != stride and nk >= 1024:
        km = torch.nn.functional.pad(km, (0, 0, 0, stride - nk))
    max_rows = (32 << 20) // (3 * stride * qm.element_size())
    chunk = min(rows, max(128, max_rows // 128 * 128))
    dots = qm.new_empty((3 * chunk, stride))
    for start in range(0, rows, chunk):
        end = min(rows, start + chunk)
        torch.mm(qm[3 * start : 3 * end], km.T, out=dots[: 3 * (end - start), : km.shape[0]])
        _select[(end - start,)](dots, protected, correction, ids, k_scale, scales, start, length, nq, nk, stride, keep, scale, WIDTH=width, num_warps=max(4, width // 512))
    return ids, scales, correction


def select_blocks(
    q: torch.Tensor,
    k: torch.Tensor,
    sparsity: float = 0.8,
    *,
    sm_scale: float | None = None,
    km: torch.Tensor | None = None,
    protected: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return ascending int32 indices [heads, ceil(Q/192), keep] for unpadded Q/K.

    Pass protected_blocks() for a packed MAGI-2 request.
    The block budget rounds up so the actual skipped fraction never exceeds
    the requested sparsity. Pass the Smooth-K mean to avoid reducing K twice.
    """
    if q.ndim != 4 or k.ndim != 4 or q.shape[0] != 1 or k.shape[0] != 1 or q.shape[-1] != 128 or k.shape[2:] != (1, 128):
        raise ValueError("Expected Q [1, N, H, 128] and K [1, M, 1, 128]")
    if k.shape[1] > MAX_KV_TOKENS:
        raise ValueError(f"Sparse Sage2 supports up to {MAX_KV_TOKENS} KV tokens, got {k.shape[1]}")
    if not q.shape[1] or not k.shape[1] or q.stride(-1) != 1 or k.stride(-1) != 1 or q.device != k.device or q.dtype != k.dtype:
        raise ValueError("Q and K must be nonempty and share dtype and device with contiguous head dimensions")
    heads = q.shape[2]
    nq = triton.cdiv(q.shape[1], 192)
    nk = triton.cdiv(k.shape[1], 128)
    keep = _budget(nk, sparsity)
    if keep == nk:
        return torch.arange(nk, dtype=torch.int32, device=q.device).expand(heads, nq, nk).contiguous()
    if km is None:
        km = k.mean(dim=1, keepdim=True)
    elif km.numel() != 128 or km.device != k.device or not km.is_contiguous():
        raise ValueError("Smooth-K center must contain 128 contiguous elements on the K device")
    scale = 128**-0.5 if sm_scale is None else float(sm_scale)
    qm, *_ = _pool(q, km, True, scale, False)
    means, *_ = _pool(k, km, False, scale, False)
    return _rank(qm, means, heads, q.size(1), sparsity, scale, protected)[0]
