"""Shared W8A8 GEMM with masked loads and optional TMA paths."""

import triton
import triton.language as tl


@triton.jit
def _tile(pid, mt, nt, GROUP: tl.constexpr):
    # Consecutive CTAs share a weight tile across a small band of rows.
    band = pid // (GROUP * nt)
    first = band * GROUP
    h = tl.minimum(mt - first, GROUP)
    local = pid - first * nt
    return first + local % h, local // h


@triton.jit
def w8a8(
    A,
    B,
    SA,
    SB,
    Bias,
    Y,
    M,
    N,
    K,
    AM,
    AK,
    BK,
    BN,
    BM: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    GROUP: tl.constexpr,
    INT: tl.constexpr,
    TMA: tl.constexpr,
    EXACT: tl.constexpr,
    WIDE: tl.constexpr,
    PERSIST: tl.constexpr,
):
    mt = tl.cdiv(M, BM)
    nt = tl.cdiv(N, BT)
    start = tl.program_id(0)
    stop = mt * nt if PERSIST else start + 1
    for pid in range(start, stop, tl.num_programs(0)):
        pm, pn = _tile(pid, mt, nt, GROUP)
        rows = pm * BM + tl.arange(0, BM)
        cols = pn * BT + tl.arange(0, BT)
        if WIDE:
            rows = rows.to(tl.int64)
            cols = cols.to(tl.int64)
        acc = tl.full((BM, BT), 0, tl.int32 if INT else tl.float32)
        for d in range(tl.cdiv(K, BD)):
            if TMA:
                a = A.load([pm * BM, d * BD])
                b = B.load([pn * BT, d * BD])
            else:
                k = d * BD + tl.arange(0, BD)
                if WIDE:
                    k = k.to(tl.int64)
                pa = A + rows[:, None] * AM + k[None, :] * AK
                pb = B + cols[:, None] * BN + k[None, :] * BK
                if EXACT:
                    a = tl.load(pa)
                    b = tl.load(pb)
                else:
                    a = tl.load(pa, (rows[:, None] < M) & (k[None, :] < K), 0.0)
                    b = tl.load(pb, (cols[:, None] < N) & (k[None, :] < K), 0.0)
            if INT:
                acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.int32)
            else:
                acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.float32)
        sx = tl.load(SA + rows, rows < M, 0.0)
        sw = tl.load(SB + cols, cols < N, 0.0)
        y = acc.to(tl.float32) * sx[:, None] * sw[None, :]
        if Bias is not None:
            y += tl.load(Bias + cols, cols < N, 0.0).to(tl.float32)[None, :]
        out = Y + rows[:, None] * N + cols[None, :]
        if EXACT:
            tl.store(out, y)
        else:
            tl.store(out, y, (rows[:, None] < M) & (cols[None, :] < N))
