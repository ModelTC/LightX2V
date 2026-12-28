"""FP8 quantizer and GEMM in Triton for RDNA4 (gfx1200, gfx1201), where they are at least twice as fast as those of AITER."""

import torch
import triton
import triton.language as tl


@triton.jit
def _quantize_kernel(X, Q, SCALE, K, stride_x, qmax, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < K
    x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x)), eps) / qmax
    tl.store(Q + row * K + cols, tl.clamp(x / scale, -qmax, qmax), mask=mask)
    tl.store(SCALE + row, scale)


def quantize(x, qmax, eps):
    k = x.shape[-1]
    matrix = x.reshape(-1, k)
    if matrix.stride(1) != 1:
        matrix = matrix.contiguous()
    m = matrix.shape[0]
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    scale = torch.empty((m, 1), dtype=torch.float32, device=x.device)
    if m:
        _quantize_kernel[(m,)](matrix, q, scale, k, matrix.stride(0), qmax, eps, BLOCK=triton.next_power_of_2(k), num_warps=8)
    return q.view(x.shape), scale


@triton.jit
def _gemm_kernel(
    A,
    B,
    A_SCALES,
    B_SCALES,
    BIAS,
    C,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    # Consecutive programs share a tile of B.
    pid = tl.program_id(0)
    width = GROUP_M * tl.cdiv(N, BLOCK_N)
    group = pid // width
    group_size = min(tl.cdiv(M, BLOCK_M) - group * GROUP_M, GROUP_M)
    rm = (group * GROUP_M + pid % group_size) * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = (pid % width // group_size) * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    # Rows and columns behind the end wrap around, so that these loads need no mask.
    ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M)
    rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N)
    # M * K and M * N exceed 2^31 for long videos.
    A += ram[:, None].to(tl.int64) * stride_am + rk[None, :] * stride_ak
    B += rk[:, None] * stride_bk + rbn[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        if EVEN_K:
            a = tl.load(A)
            b = tl.load(B)
        else:
            left = K - k * BLOCK_K
            a = tl.load(A, mask=rk[None, :] < left, other=0.0)
            b = tl.load(B, mask=rk[:, None] < left, other=0.0)
        acc = tl.dot(a, b, acc, out_dtype=tl.float32, input_precision=None)
        A += BLOCK_K * stride_ak
        B += BLOCK_K * stride_bk

    rows, cols = rm < M, rn < N
    out = acc * tl.load(A_SCALES + rm, mask=rows, other=0.0)[:, None] * tl.load(B_SCALES + rn, mask=cols, other=0.0)[None, :]
    if BIAS is not None:
        out += tl.load(BIAS + rn, mask=cols, other=0.0).to(tl.float32)[None, :]
    tl.store(C + rm[:, None].to(tl.int64) * N + rn[None, :], out.to(C.dtype.element_ty), mask=rows[:, None] & cols[None, :])


def scaled_mm(a, b, scale_a, scale_b, out_dtype, bias=None):
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty((m, n), dtype=out_dtype, device=a.device)
    # The fastest of 40 configurations for the layers of MiniMax-H3 on gfx1201.
    block_m, block_n, block_k = 128, 256, 64
    if m:
        _gemm_kernel[(triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)](
            a,
            b,
            scale_a.float().contiguous(),
            scale_b.float().contiguous(),
            bias,
            out,
            m,
            n,
            k,
            *a.stride(),
            *b.stride(),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            GROUP_M=8,
            EVEN_K=k % block_k == 0,
            num_stages=2,
            num_warps=8,
        )
    return out
