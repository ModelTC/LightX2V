"""Host side of prepare.hip and attention.hip."""

import ctypes
import math
from functools import cache
from pathlib import Path

import torch

from lightx2v_platform.base.amd_rocm import is_rdna4

from .hiprtc import Program

HEAD_DIM = 128
_CLUSTERS = 4  # NC in both sources
_QUERIES = {"false": 256, "true": 512}  # per workgroup of fp8_attn_kernel<BF16>: QUERIES * BATCHES
_E4M3_MAX = 448
# Largest contribution of one channel to a score, in nats, before the scores of a head are computed from bf16 instead of FP8.
# MiniMax-H3: 99% of all heads are below 26, and the ones that FP8 breaks are above 240.
_FP8_SCORE_LIMIT = 64


class _Input(ctypes.Structure):
    """struct Input in attention.hip."""

    _fields_ = [
        *((name, ctypes.c_void_p) for name in ("q8", "k8", "v8", "bias", "label", "q", "k", "wide", "sv", "out")),
        ("unit", ctypes.c_float),
        *((name, ctypes.c_int) for name in ("n", "nq", "nk", "h", "q_n", "q_h", "k_n", "k_h")),
    ]


@cache
def _programs(device_index):
    if not is_rdna4(device_index):
        raise RuntimeError("rdna4_fp8_attn requires an RDNA4 GPU (gfx1200 or gfx1201)")
    source = lambda name: (Path(__file__).parent / name).read_text()  # noqa: E731
    prepare = Program(source("prepare.hip"), ("stats_kernel", "cluster_kernel", "rows_kernel<false>", "rows_kernel<true>", "values_kernel"))
    return prepare, Program(source("attention.hip"), ("fp8_attn_kernel<false>", "fp8_attn_kernel<true>"))


def _blocks(n, size):
    return (n + size - 1) // size


def fp8_attention(q, k, v, softmax_scale=None):
    """Non-causal self-attention of one sequence. q, k, v: bf16 [N, H, 128] with any strides in front of the channels. Returns bf16 [N, H, 128]."""
    n, h, d = q.shape
    device = q.device
    with torch.cuda.device(device):
        prepare, attention = _programs(torch.cuda.current_device())
        empty = lambda *shape, dtype=torch.float32: torch.empty(shape, dtype=dtype, device=device)  # noqa: E731

        def stats(x, parts):
            """Per head and channel: the sum over each of `parts` ranges of rows, and the largest magnitude over all rows."""
            total, largest = empty(parts, h, d), empty(parts, h, d)
            prepare.launch("stats_kernel", (parts, h), x, total, largest, n, parts, x.stride(0), x.stride(1))
            return total, largest.amax(0)

        groups = _blocks(n, 32)
        nq, nk = _blocks(n, 256) * 256, groups * 32
        # With these scales q.k is 8 * log2(p), up to a constant per query.
        unit = 8 * math.log2(math.e) * (d**-0.5 if softmax_scale is None else softmax_scale)

        # Removing the means of Q and K lowers the rounding error of FP8. The bias below restores the scores exactly.
        (q_sum, q_max), (k_sum, k_max), (_, v_max) = stats(q, groups), stats(k, 8), stats(v, 8)
        q_mean, k_mean = empty(h, _CLUSTERS, d), k_sum.sum(0) / n
        label = empty(h, nq // 32, dtype=torch.int32)
        prepare.launch("cluster_kernel", (h, 1), q_sum, q_mean, label, n, groups, nq // 32)
        q_max = (q_max + q_mean.abs().amax(1)).amax(1).clamp_min(1e-20)
        k_max = (k_max + k_mean.abs()).amax(1).clamp_min(1e-20)

        # Q and K share the range equally. The limit keeps them below 28, and below the e4m3 maximum after the transform in prepare.hip,
        # which can enlarge a value by sqrt(128).
        wide = (unit * q_max * k_max > 8 * math.log2(math.e) * _FP8_SCORE_LIMIT).int()
        q_scale = (unit * k_max / q_max).sqrt()
        k_scale = unit / q_scale
        v_scale = (v_max / _E4M3_MAX).clamp_min(1e-20)

        q8, k8, v8 = (empty(h, rows, d, dtype=torch.uint8) for rows in (nq, nk, nk))
        bias = empty(h, _CLUSTERS, nk)
        prepare.launch("rows_kernel<false>", (nq // 32, h), q, q_mean, label, q_scale, None, q8, None, n, nq, q.stride(0), q.stride(1))
        prepare.launch("rows_kernel<true>", (groups, h), k, k_mean, None, k_scale, q_mean * unit, k8, bias, n, nk, k.stride(0), k.stride(1))
        prepare.launch("values_kernel", (groups, h), v, v_scale, v8, n, nk, v.stride(0), v.stride(1))

        out = empty(n, h, d, dtype=torch.bfloat16)
        pointers = (t.data_ptr() for t in (q8, k8, v8, bias, label, q, k, wide, v_scale, out))
        args = _Input(*pointers, unit, n, nq, nk, h, q.stride(0), q.stride(1), k.stride(0), k.stride(1))
        # Every head is computed by one of the two kernels, see `wide`.
        for bf16, queries in _QUERIES.items():
            attention.launch(f"fp8_attn_kernel<{bf16}>", (_blocks(n, queries), h), args)
        return out
