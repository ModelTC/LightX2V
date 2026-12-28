"""Per-row FP8 and INT8 activation quantization."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _quantize_values(x, amax, scale, QMAX: tl.constexpr, INT: tl.constexpr):
    if not INT and QMAX != 448.0:
        q = x.to(tl.float32) / scale
    else:
        q = x.to(tl.float32) * (QMAX / amax)
    if INT:
        return libdevice.rint(q).to(tl.int8)
    else:
        return tl.clamp(q, -QMAX, QMAX).to(tl.float8e4nv)


@triton.jit
def quant_rows(
    X,
    Q,
    S,
    M,
    K: tl.constexpr,
    SX,
    QMAX: tl.constexpr,
    EPS: tl.constexpr,
    INT: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
    WIDE: tl.constexpr,
    CACHE: tl.constexpr,
    EVICTION: tl.constexpr,
):
    if R == 1 and K <= C:
        # A single CTA covers one complete row and retains the input in registers.
        row = tl.program_id(0)
        if WIDE:
            row = row.to(tl.int64)
        col = tl.arange(0, C)
        x = tl.load(X + row * SX + col, col < K, 0, cache_modifier=CACHE, eviction_policy=EVICTION)
        amax = tl.maximum(tl.max(tl.abs(x), 0).to(tl.float32), EPS)
        scale = amax * (1.0 / QMAX)
        tl.store(S + row, scale)
        q = _quantize_values(x, amax, scale, QMAX, INT)
        tl.store(Q + row * K + col, q, col < K, cache_modifier=CACHE)
    else:
        rows = tl.program_id(0) * R + tl.arange(0, R)
        if WIDE:
            rows = rows.to(tl.int64)
        cols = tl.arange(0, C)
        amax = tl.full((R,), EPS, tl.float32)
        # A typical row fits in registers. Only very long rows need a second pass.
        for j in range(tl.cdiv(K, C)):
            idx = j * C + cols
            valid = (rows[:, None] < M) & (idx[None, :] < K)
            x = tl.load(X + rows[:, None] * SX + idx[None, :], valid, 0)
            amax = tl.maximum(amax, tl.max(tl.abs(x), 1).to(tl.float32))
        scale = amax * (1.0 / QMAX)
        tl.store(S + rows, scale, rows < M)
        for j in range(tl.cdiv(K, C)):
            idx = j * C + cols
            valid = (rows[:, None] < M) & (idx[None, :] < K)
            x = tl.load(X + rows[:, None] * SX + idx[None, :], valid, 0)
            q = _quantize_values(x, amax[:, None], scale[:, None], QMAX, INT)
            tl.store(Q + rows[:, None] * K + idx[None, :], q, valid)
