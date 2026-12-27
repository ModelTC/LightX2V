"""Dense SM120 E4M3 GEMM with per-row and per-channel scaling."""

import threading

import torch
import triton
import triton.language as tl

from ... import hardware


@triton.jit
def fp8_mm(
    A,
    B,
    SA,
    SB,
    Bias,
    Y,
    M,
    N,
    K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    Partial,
    tail,
):
    # B is a [K, N] view of contiguous [N, K] weights. Dispatch guarantees
    # complete N/K tiles. M is the variable token count and can have a tail.
    pid = tl.program_id(0)
    mt = tl.cdiv(M, BM)
    nt = N // BN
    if Partial is not None:
        # Split only an underfilled last wave. Earlier tiles keep a single
        # accumulator; the final tiles have two contiguous ranges of K.
        first = mt * nt - tail
        split = pid >= first
        local = tl.maximum(pid - first, 0)
        part = local // tail
        pid = tl.where(split, first + local % tail, pid)
    if GROUP_M == 0:
        i, j = pid % mt, pid // mt
    elif GROUP_M == 1:
        i, j = pid // nt, pid % nt
    else:
        first = pid // (GROUP_M * nt) * GROUP_M
        height = tl.minimum(mt - first, GROUP_M)
        local = pid - first * nt
        i, j = first + local % height, local // height

    rows = i * BM + tl.arange(0, BM)
    cols = j * BN + tl.arange(0, BN)
    d = tl.arange(0, BK)
    steps = K // BK
    if Partial is not None:
        valid_rows = tl.where(rows < M, rows, 0)
        begin = steps * part // 2
        steps = tl.where(split, steps * (part + 1) // 2 - begin, steps)
        pa = A + valid_rows[:, None] * K + d[None, :] + begin * BK
        pb = B + cols[:, None] * K + d[None, :] + begin * BK
    else:
        pa = A + rows[:, None] * K + d[None, :]
        pb = B + cols[:, None] * K + d[None, :]
    sa = tl.load(SA + rows, rows < M, 0.0)
    sb = tl.load(SB + cols)
    acc = tl.zeros((BM, BN), tl.float32)
    for _ in range(steps):
        if Partial is not None:
            a = tl.load(pa, cache_modifier=".cg")
            b = tl.load(pb, cache_modifier=".cg")
        else:
            a = tl.load(pa, rows[:, None] < M, 0.0)
            b = tl.load(pb)
        acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.float32)
        pa += BK
        pb += BK

    if Partial is not None:
        if split:
            offset = local * BM * BN
            tl.store(Partial + offset + tl.arange(0, BM)[:, None] * BN + tl.arange(0, BN)[None, :], acc)
            return
    y = acc * sa[:, None] * sb[None, :]
    if Bias is not None:
        y += tl.load(Bias + cols).to(tl.float32)[None, :]
    tl.store(Y + rows[:, None] * N + cols[None, :], y, rows[:, None] < M, cache_modifier=".cg")


@triton.jit
def _reduce_fp8_tail(Partial, Y, SA, SB, M, N, TAIL, BM: tl.constexpr, BN: tl.constexpr, BR: tl.constexpr):
    p = tl.program_id(0)
    nt = tl.cdiv(N, BN)
    first = tl.cdiv(M, BM) * nt - TAIL
    tile = first + p // (BM // BR)
    chunk = p % (BM // BR)
    m = (tile // nt) * BM + chunk * BR + tl.arange(0, BR)
    n = (tile % nt) * BN + tl.arange(0, BN)
    sx = tl.load(SA + m, m < M, other=0.0)
    sw = tl.load(SB + n)
    ptr = Partial + p * BR * BN + tl.arange(0, BR)[:, None] * BN + tl.arange(0, BN)[None, :]
    acc = tl.load(ptr) + tl.load(ptr + TAIL * BM * BN)
    out = acc * sx[:, None] * sw[None, :]
    tl.store(Y + m[:, None] * N + n[None, :], out, m[:, None] < M, cache_modifier=".cg")


def split_tail(a, b, sa, sb, out, tail, count):
    m, k = a.shape
    n = b.shape[1]
    partial = torch.empty((2, tail, 128, 128), device=a.device, dtype=torch.float32)
    fp8_mm[(count + tail,)](a, b, sa, sb, None, out, m, n, k, 128, 128, 128, 1, partial, tail, num_warps=4, num_stages=2)
    _reduce_fp8_tail[(tail * 4,)](partial, out, sa, sb, m, n, tail, 128, 128, 32, num_warps=4, num_stages=1)


# Streams belong to the calling thread. Plans may be shared by multiple threads;
# they cache only executable code, row slices and scalar launch parameters.
_streams = threading.local()


def _side_stream(device, main):
    streams = _streams.__dict__
    key = (device, main.cuda_stream)
    if key not in streams:
        if len(streams) >= 32:
            streams.clear()
        streams[key] = torch.cuda.Stream(device=device)
    return streams[key]


def _boundaries(m, n, sms):
    # Express the grid in waves (one block per SM). A wide projection only
    # needs a short first GEMM to cover quantization of the remaining rows.
    mt, nt = triton.cdiv(m, 128), n // 128
    waves = triton.cdiv(mt * nt, sms)
    if waves < 4:
        return ()
    if n >= m:
        # Use about one fifth of M. Leave room in its last wave for
        # concurrent quantization and avoid a nearly empty wave.
        target = triton.cdiv(mt, 5)
        choices = range(max(1, target - 1), min(mt, target + 2))
        step = min(choices, key=lambda rows: abs((rows * nt) % sms - 0.75 * sms), default=0)
        return (step * 128,) if step else ()

    # For narrower projections avoid creating extra partially occupied waves.
    parts = 3 if waves >= 12 else 2
    step = round(waves / parts) * sms // nt
    last = mt - step * (parts - 1)
    if step == 0 or last <= 0 or (parts - 1) * triton.cdiv(step * nt, sms) + triton.cdiv(last * nt, sms) > waves:
        return ()
    return tuple(i * step * 128 for i in range(1, parts))


def prepare_pipeline(x, b, sb):
    """Bind the same selected kernels to disjoint, tile-aligned slices."""
    from .. import dispatch

    m, k = x.shape
    n = b.shape[1]
    if not n or n % 128 or k % 128 or m * k < 2**25:
        return None
    cuts = _boundaries(m, n, hardware.get_device_info(x.device)[1])
    if not cuts:
        return None
    q = x.new_empty((m, k), dtype=b.dtype)
    config = dispatch.mm_config(q, b, None, x.dtype)
    if config[0] != 128 or config[-1] != dispatch._SM120_FP8:
        return None
    sa = x.new_empty((m, 1), dtype=torch.float32)
    out = x.new_empty((m, n))
    qconfig = dispatch.quant_config(x, False, 448.0, 1e-12)
    runs = []
    for lo, hi in zip((0, *cuts), (*cuts, m)):
        rows = slice(lo, hi)
        quant, args = dispatch.launch_q(x[rows], q[rows], sa[rows], 448.0, 1e-12, qconfig)
        mm = dispatch.launch_mm(q[rows], b, sa[rows], sb, None, out[rows], config)
        runs.append((rows, quant, args, mm))

    def run(x, b, sb):
        q = x.new_empty((m, k), dtype=b.dtype)
        sa = x.new_empty((m, 1), dtype=torch.float32)
        y = x.new_empty((m, n))
        main = torch.cuda.current_stream()
        side = _side_stream(x.device, main)
        capture = torch.cuda.is_current_stream_capturing()
        rows, quant, args, mm = runs[0]
        quant(x[rows], q[rows], sa[rows], *args)
        for nxt, quant, args, next_mm in runs[1:]:
            # Keep both dependencies explicit in CUDA Graphs. Launch the
            # short quantizer first in eager mode to hide host dispatch time.
            side.wait_stream(main)
            try:
                if capture:
                    with torch.cuda.stream(side):
                        mm.run(q[rows], b, sa[rows], sb, None, y[rows], *mm.args)
                    quant(x[nxt], q[nxt], sa[nxt], *args)
                else:
                    with torch.cuda.stream(side):
                        quant(x[nxt], q[nxt], sa[nxt], *args)
                    mm.run(q[rows], b, sa[rows], sb, None, y[rows], *mm.args)
            finally:
                main.wait_stream(side)
            rows, mm = nxt, next_mm
        mm.run(q[rows], b, sa[rows], sb, None, y[rows], *mm.args)
        return y

    return run, out
