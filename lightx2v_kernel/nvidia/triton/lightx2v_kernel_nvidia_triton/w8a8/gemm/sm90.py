"""SM90 persistent W8A8 warp-specialized pipeline using Triton Gluon.

A dedicated producer warp feeds a ring of swizzled TMA tiles. Consumers
release each slot only after the next WGMMA has entered the queue, so
wait_group(1) guarantees that all users of the previous slot have retired.
The final wait drains outstanding work before reusing the accumulator.
"""

from functools import lru_cache

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import mbarrier as mb
from triton.experimental.gluon.language.nvidia.hopper import tma, warpgroup_mma, warpgroup_mma_init, warpgroup_mma_wait
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from ... import hardware
from ..dispatch import BoundMM, _put


@gluon.jit
def _coords(pid, mt, nt, G: gl.constexpr):
    base = pid // (nt * G) * G
    height = gl.minimum(mt - base, G)
    offset = pid - base * nt
    return base + offset % height, offset // height


@gluon.jit
def _producer(A, B, X, W, full, free, m, n, G: gl.constexpr, k, BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, S: gl.constexpr):
    nt = (n + BN - 1) // BN
    mt = (m + BM - 1) // BM
    start = gl.program_id(0)
    step = gl.num_programs(0)
    for pid in range(start, mt * nt, step):
        # Barrier parity advances across output tiles without resetting the ring.
        offset = (pid - start) // step * (k // BK)
        i, j = _coords(pid, mt, nt, G)
        # Empty barriers start in phase zero. The first pass uses the opposite parity.
        for d in range(k // BK):
            slot = (offset + d) % S
            mb.wait(free.index(slot), (((offset + d) // S) & 1) ^ 1)
            bar = full.index(slot)
            mb.expect(bar, (BM + BN) * BK)
            tma.async_copy_global_to_shared(A, [i * BM, d * BK], bar, X.index(slot))
            tma.async_copy_global_to_shared(B, [j * BN, d * BK], bar, W.index(slot))


@gluon.jit
def _consumer(
    SA,
    SB,
    Y,
    G: gl.constexpr,
    m,
    n,
    X,
    W,
    full,
    free,
    k,
    BM: gl.constexpr,
    BN: gl.constexpr,
    BK: gl.constexpr,
    S: gl.constexpr,
    L: gl.constexpr,
    INT: gl.constexpr,
):
    nt = (n + BN - 1) // BN
    mt = (m + BM - 1) // BM
    start = gl.program_id(0)
    step = gl.num_programs(0)
    for pid in range(start, mt * nt, step):
        # Barrier parity advances across output tiles without resetting the ring.
        offset = (pid - start) // step * (k // BK)
        i, j = _coords(pid, mt, nt, G)
        # Request row and column scales while the producer starts the next tile.
        row = i * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, L))
        col = j * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, L))
        sa = gl.load(SA + row, row < m, 0.0)
        sb = gl.load(SB + col, col < n, 0.0)
        acc = warpgroup_mma_init(gl.full((BM, BN), 0, gl.int32 if INT else gl.float32, layout=L))
        for d in range(k // BK):
            slot = (offset + d) % S
            mb.wait(full.index(slot), ((offset + d) // S) & 1)
            acc = warpgroup_mma(X.index(slot), W.index(slot).permute([1, 0]), acc, use_acc=d > 0, is_async=True)
            acc = warpgroup_mma_init(warpgroup_mma_wait(1, deps=[acc]))
            mb.arrive(free.index((offset + d + S - 1) % S), pred=d > 0)
        result = warpgroup_mma_wait(0, deps=[acc])
        mb.arrive(free.index((offset + k // BK - 1) % S))
        y = result.to(gl.float32) * sa[:, None] * sb[None, :]
        if Y.dtype.element_ty == gl.float32:
            gl.store(Y + row[:, None] * n + col[None, :], y, (row[:, None] < m) & (col[None, :] < n))
        else:
            # Exchange WGMMA fragments after rounding for contiguous 128-bit stores.
            P: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [gl.num_warps(), 1], [1, 0])
            rr = i * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, P))
            cc = j * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, P))
            v = gl.convert_layout(y.to(Y.dtype.element_ty), P)
            gl.store(Y + rr[:, None] * n + cc[None, :], v, (rr[:, None] < m) & (cc[None, :] < n))


@gluon.jit
def _ws(
    A, B, SA, SB, Y, m, n, k, BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, S: gl.constexpr, G: gl.constexpr, INT: gl.constexpr
):
    L: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[gl.num_warps(), 1], instr_shape=[16, 128 if INT else BN, 32])
    X = gl.allocate_shared_memory(A.dtype, [S, BM, BK], A.layout)
    W = gl.allocate_shared_memory(B.dtype, [S, BN, BK], B.layout)
    full = gl.allocate_shared_memory(gl.int64, [S, 1], mb.MBarrierLayout())
    free = gl.allocate_shared_memory(gl.int64, [S, 1], mb.MBarrierLayout())
    for r in gl.static_range(S):
        mb.init(full.index(r), count=1)
        mb.init(free.index(r), count=1)
    gl.warp_specialize(
        [
            (_consumer, (SA, SB, Y, G, m, n, X, W, full, free, k, BM, BN, BK, S, L, INT)),
            (_producer, (A, B, X, W, full, free, m, n, G, k, BM, BN, BK, S)),
        ],
        [1],
        [40],
    )
    for r in gl.static_range(S):
        mb.invalidate(full.index(r))
        mb.invalidate(free.index(r))


@lru_cache(None)
def _layout(bk):
    return gl.NVMMASharedLayout(swizzle_byte_width=bk, element_bitwidth=8)


_bound = {}


def launch(a, b, sa, sb, out, bm, bn, bk, s, g, nw):
    m, k = a.shape
    n = b.shape[1]
    assert k % bk == 0 and s >= 2 and m * n < 2**31
    layout = _layout(bk)
    x = TensorDescriptor(a, (m, k), a.stride(), [bm, bk], layout)
    w = TensorDescriptor(b, (n, k), (b.stride(1), 1), [bn, bk], layout)
    args = (m, n, k, bm, bn, bk, s, g, a.dtype == torch.int8)
    key = (a.device, out.dtype, args, nw, a.stride(0), b.stride(1), sa.data_ptr() % 16, sb.data_ptr() % 16)
    run = _bound.get(key)
    if run is None:
        count = hardware.get_device_info(a.device)[1]
        kernel = _ws[(count,)](x, w, sa, sb, out, *args, num_warps=nw)
        run = kernel[(count, 1, 1)]
        _put(_bound, key, run)
    else:
        run(x, w, sa, sb, out, *args)
    return BoundMM(run, args, TensorDescriptor, ([bm, bk], layout), ([bn, bk], layout), False)
