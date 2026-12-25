# SPDX-License-Identifier: Apache-2.0
"""SM120 ranked experts with row-major NVFP4 blocks and fused SwiGLU7."""

import torch
import triton
import triton.language as tl

# Use the E4M3 range for weight blocks up to unit scale. Activations are
# already bounded by SwiGLU7 or normalized upstream and use unit global scale.
WEIGHT_GAIN = torch.finfo(torch.float8_e4m3fn).max


@triton.jit
def pack_nvfp4(x, M: tl.constexpr, K: tl.constexpr, GAIN: tl.constexpr, SEARCH: tl.constexpr = False, CANDIDATES: tl.constexpr = 127):
    blocks = x.reshape(M, K // 16, 16).to(tl.float32)
    peak = tl.max(tl.abs(blocks), 2) * GAIN
    if GAIN != 1.0 or SEARCH:
        # The offline calibration restricts the search, never the block's actual amplitude.
        best = tl.full((M, K // 16), float("inf"), tl.float32)
        sf = tl.full((M, K // 16), 0.0, tl.float32)
        for i in tl.static_range(7):
            if CANDIDATES & (1 << i):
                scale = tl.clamp(peak / (4.0 + 0.5 * i), 2.0**-9, 448.0).to(tl.float8e4nv).to(tl.float32)
                value = tl.abs(blocks) * (GAIN / scale[:, :, None])
                step = tl.where(value < 2.0, 0.5, tl.where(value < 4.0, 1.0, 2.0))
                rounded = tl.minimum(tl.floor(value / step + 0.5) * step, 6.0)
                diff = rounded * scale[:, :, None] - tl.abs(blocks) * GAIN
                error = tl.sum(diff * diff, 2)
                sf = tl.where(error < best, scale, sf)
                best = tl.minimum(error, best)
        sf = sf.to(tl.float8e4nv)
    else:
        sf = tl.clamp(peak / 6.0, 2.0**-9, 448.0).to(tl.float8e4nv)
    normalized = blocks * (GAIN / sf.to(tl.float32))[:, :, None]
    lo, hi = tl.split(normalized.reshape(M, K // 2, 2))
    packed = tl.inline_asm_elementwise(
        """{ .reg .b8 b;
        cvt.rn.satfinite.e2m1x2.f32 b, $2, $1;
        mov.b32 $0, {b, 0, 0, 0}; }""",
        constraints="=r,f,f",
        args=[lo, hi],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    return packed.to(tl.uint8), sf


@triton.jit
def _quant(x, q, s, K: tl.constexpr, GAIN: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    a = tl.load(x + row * K + tl.arange(0, K))
    packed, sf = pack_nvfp4(a, 1, K, GAIN)
    tl.store(q + row * (K // 2) + tl.arange(0, K // 2), packed.reshape(K // 2))
    tl.store(s + row * (K // 16) + tl.arange(0, K // 16), sf.reshape(K // 16))


def quantize(x, gain=WEIGHT_GAIN):
    k = x.shape[-1]
    q = x.new_empty((*x.shape[:-1], k // 2), dtype=torch.uint8)
    s = x.new_empty((*x.shape[:-1], k // 16), dtype=torch.float8_e4m3fn)
    _quant[(x.numel() // k,)](x, q, s, k, gain)
    return q, s


@triton.jit
def _gemm(x, xs, w, ws, experts, padded, y, ys, alpha, limit, N: tl.constexpr, K: tl.constexpr, GAIN: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    tiles = tl.load(padded) // BM * (N // BN)
    for tile in tl.range(tl.program_id(0), tiles, tl.num_programs(0)):
        block = tile // (N // BN)
        col = (tile % (N // BN)) * BN
        expert = tl.load(experts + block)
        m = block * BM + tl.arange(0, BM)
        n = expert.to(tl.int64) * N + col + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), tl.float32)
        for i in range(K // BK):
            k = i * (BK // 2) + tl.arange(0, BK // 2)
            sk = i * (BK // 16) + tl.arange(0, BK // 16)
            a = tl.load(x + m[:, None] * (K // 2) + k[None, :])
            b = tl.load(w + n[:, None] * (K // 2) + k[None, :])
            sa = tl.load(xs + m[:, None] * (K // 16) + sk[None, :])
            sb = tl.load(ws + n[:, None] * (K // 16) + sk[None, :])
            acc = tl.dot_scaled(a, sa, "e2m1", b.T, sb, "e2m1", acc)
        acc *= 1.0 / GAIN
        if ys is not None:
            g, u = tl.split(acc.reshape(BM, BN // 2, 2))
            g = tl.minimum(g, limit)
            h = g * tl.sigmoid(alpha * g) * (tl.clamp(u, -limit, limit) + 1.0)
            q, sf = pack_nvfp4(h, BM, BN // 2, 1.0)
            tl.store(y + m[:, None] * (N // 4) + col // 4 + tl.arange(0, BN // 4)[None, :], q)
            tl.store(ys + m[:, None] * (N // 32) + col // 32 + tl.arange(0, BN // 32)[None, :], sf)
        else:
            tl.store(y + m[:, None] * N + col + tl.arange(0, BN)[None, :], acc)


def ranked_experts(x, xs, w13, s13, w2, s2, experts, padded, y, alpha, limit, bm, sms):
    m, d = y.shape
    inter = w13.shape[1] // 2
    h = x.new_empty((m, inter // 2))
    hs = xs.new_empty((m, inter // 16))
    _gemm[(sms,)](x, xs, w13, s13, experts, padded, h, hs, alpha, limit, inter * 2, d, WEIGHT_GAIN, bm, 128, 128, num_stages=3)
    bk = 256 if inter % 256 == 0 else 128
    _gemm[(sms,)](h, hs, w2, s2, experts, padded, y, None, alpha, limit, d, inter, WEIGHT_GAIN, bm, 128, bk, num_stages=3)
