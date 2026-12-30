from typing import NamedTuple

import torch
import triton

from .. import hardware
from .gemm import w8a8
from .quant import quant_rows

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except ImportError:
    TensorDescriptor = None
_DESCRIPTORS = TensorDescriptor is not None and hasattr(triton.language, "make_tensor_descriptor")


# The last element of each MM config is persisted as an integer in tuning caches.
_MASKED = 0
_TMA = 1
_PERSISTENT_TMA = 2
_WARP_SPECIALIZED = 3
_SM120_FP8 = 4


# Rebind only Triton versions whose compiled kernel argument ABI was checked.
# Other versions always use the ordinary JIT launch path.
_CAN_BIND = triton.__version__.startswith("3.6.") and not triton.knobs.runtime.interpret
_quant_plans = {}
_linear_plans = {}
_mm_plans = {}


class BoundMM(NamedTuple):
    """Compiled code and scalar metadata. Only TMA paths need descriptors."""

    run: object
    args: tuple
    descriptor: type | None
    a_spec: tuple
    b_spec: tuple
    has_bias_slot: bool


def _put(cache, key, value):
    # All plans are per process, bounded and independent of the CUDA stream.
    if len(cache) >= 256:
        cache.clear()
    cache[key] = value


def launch_q(x, q, s, qmax, eps, config):
    m, k = x.shape
    r, warps = config
    c = min(16384, 1 << (k - 1).bit_length())
    if k > 16384 and k % 16:
        c = 8192
    wide = m * max(x.stride(0), k) >= 2**31
    count = (m + r - 1) // r
    cache, eviction = "", ""
    if (
        r == 1
        and k <= c
        and x.dtype == torch.bfloat16
        and q.dtype == torch.float8_e4m3fn
        and qmax == 448.0
        and hardware.get_device_info(x.device)[0] == 120
    ):
        # Stream the BF16 source when the FP8 result still fits in L2.
        # For larger results, bypass L1 on both sides of the conversion.
        l2 = getattr(torch.cuda.get_device_properties(x.device), "L2_cache_size", 0)
        if l2 and m * k * 5 > l2 * 4:
            cache = ".cg"
        elif l2 and m * k * 2 > l2:
            eviction = "evict_first"
    args = (m, k, x.stride(0), qmax, eps, q.dtype == torch.int8, r, c, wide, cache, eviction)
    kernel = quant_rows[(count,)](x, q, s, *args, num_warps=warps)
    if _CAN_BIND:
        return kernel[(count, 1, 1)], args


def launch_mm(a, b, sa, sb, bias, out, config, *, standalone=False):
    m, k = a.shape
    n = b.shape[1]
    bm, bn, bk, warps, stages, group, mode = config
    count = ((m + bm - 1) // bm) * ((n + bn - 1) // bn)
    if mode == _WARP_SPECIALIZED:
        from .gemm.sm90 import launch

        return launch(a, b, sa, sb, out, bm, bn, bk, stages, group, warps)
    if mode == _SM120_FP8:
        from .gemm.sm120 import fp8_mm, split_tail

        # A standalone GEMM cannot overlap with the preceding quantizer.
        # Split its last wave only if the extra CTAs fit in that wave.
        if standalone and bias is None and bm == 128 and group == 1 and m > n and k >= n and k >= 256:
            sms = hardware.get_device_info(a.device)[1]
            tail = count % sms
            if count >= 8 * sms and 0 < tail <= sms // 2:
                return split_tail(a, b, sa, sb, out, tail, count)

        args = (m, n, k, bm, bn, bk, group, None, 0)
        bind = _CAN_BIND and bias is None
        if bind:
            key = (a.device, out.dtype, config, args, sa.data_ptr() % 16, sb.data_ptr() % 16)
            plan = _mm_plans.get(key)
            if plan is not None:
                plan.run(a, b, sa, sb, None, out, *args)
                return plan
        # The 128x128 tile benefits from a register cap on SM120.
        kernel = fp8_mm[(count,)](a, b, sa, sb, bias, out, *args, num_warps=warps, num_stages=stages, maxnreg=240 if bm == 128 else None)
        if bind:
            plan = BoundMM(kernel[(count, 1, 1)], args, None, (), (), True)
            _put(_mm_plans, key, plan)
            return plan
        return None
    use_tma = mode != _MASKED
    if mode == _PERSISTENT_TMA:
        count = min(count, hardware.get_device_info(a.device)[1])
    exact = m % bm == n % bn == k % bk == 0
    wide = max(m * n, m * a.stride(0) + k * a.stride(1), k * b.stride(0) + n * b.stride(1)) >= 2**31
    args = (m, n, k, *a.stride(), *b.stride(), bm, bn, bk, group, a.dtype == torch.int8, use_tma, exact, wide, mode == _PERSISTENT_TMA)
    if use_tma:
        x = TensorDescriptor.from_tensor(a, [bm, bk])
        w = TensorDescriptor.from_tensor(b.T, [bn, bk])
    else:
        x, w = a, b
    # Short FP8 sequences on Hopper use raw pointers. Reuse their launchers
    # only with the same 16-byte alignment as the descriptor path.
    bind = _CAN_BIND and bias is None and (
        use_tma
        or (
            a.dtype == torch.float8_e4m3fn
            and m <= 512
            and a.stride(1) == b.stride(0) == 1
            and a.data_ptr() % 16 == b.data_ptr() % 16 == 0
            and hardware.get_device_info(a.device)[0] == 90
        )
    )
    if bind:
        key = (a.device, out.dtype, config, args, sa.data_ptr() % 16, sb.data_ptr() % 16)
        plan = _mm_plans.get(key)
        if plan is not None:
            plan.run(x, w, sa, sb, None, out, *args)
            return plan
    kernel = w8a8[(count,)](x, w, sa, sb, bias, out, *args, num_warps=warps, num_stages=stages)
    if bind:
        plan = BoundMM(kernel[(count, 1, 1)], args, TensorDescriptor if use_tma else None, ([bm, bk],), ([bn, bk],), True)
        _put(_mm_plans, key, plan)
        return plan


def default_quant(k):
    if k <= 1024:
        return (min(8, triton.next_power_of_2(2048 // k)), 4)
    return (1, 2 if k <= 2048 else 4 if k <= 4096 else 8 if k <= 6144 else 16)


def default_mm(a, b, bias=None):
    """Return (block_m, block_n, block_k, warps, stages, group_m, mode)."""
    m, k = a.shape
    n = b.shape[1]
    sm, sms = hardware.get_device_info(a.device)
    # Descriptors map rows of X and W, not of the logical transposed weight.
    aligned = (
        a.stride(1) == b.stride(0) == 1
        and a.stride(0) % 16 == b.stride(1) % 16 == 0
        and a.data_ptr() % 16 == b.data_ptr() % 16 == 0
        and k % 16 == 0
    )
    if not aligned:
        return (32 if m <= 32 else 64, 64, 32, 4, 2, 1 if m <= 32 else 8, _MASKED)
    if (
        sm == 120
        and a.dtype == torch.float8_e4m3fn
        and a.stride(0) == b.stride(1) == k
        and m >= 64
        and n % 128 == k % 128 == 0
        and max(triton.cdiv(m, 128) * 128 * max(n, k), n * k) < 2**31
    ):
        # Short reductions with a small grid benefit from more independent CTAs.
        # Larger problems prefer two resident 128x128 tiles per SM.
        if m * n <= sms * 16 * 128 * 128 and k <= 6144:
            return (64, 128, 128, 4, 3, 8, _SM120_FP8)
        # Walk M first for wide projections and N first for long reductions.
        group = 0 if n >= m else 1
        return (128, 128, 128, 4, 2, group, _SM120_FP8)
    if sm == 90 and a.dtype == torch.float8_e4m3fn and _CAN_BIND and bias is None and n % 128 == k % 128 == 0:
        # For short projections, binding the raw-pointer kernel avoids building
        # tensor maps per call. A single row tile needs more CTAs across N.
        if 32 < m < 128:
            return (64, 32 if m <= 64 else 64, 128, 4, 4, 1, _MASKED)
        if 128 <= m <= 512 and m * n < sms * 128 * 256:
            if n * k <= 32 * 1024**2:
                return (64, 128, 128, 4, 4, 8, _MASKED)
            if _DESCRIPTORS:
                return (64, 128, 128, 4, 3, 8, _TMA)
    if sm == 90 and min(m, n, k) >= 128 and _DESCRIPTORS:
        if m * n >= sms * 128 * 256:
            # The warp-specialized producer copies whole K tiles and its
            # epilogue has no bias slot. Other cases use the general TMA path.
            if bias is None and k % 128 == 0 and m * n < 2**31 and _CAN_BIND:
                # Small K favors longer runs over M for weight reuse. With
                # a long reduction keep the working set of a group smaller.
                if k < 4096:
                    # A very tall FP8 output with a short reduction benefits
                    # from distributing each wave across multiple N tiles.
                    group = 32 if a.dtype == torch.float8_e4m3fn and m >= 2 * n and n >= 2 * k else 128
                elif k >= 2 * n:
                    group = 8
                else:
                    group = 32 if a.dtype == torch.int8 and n > k else 16
                # Avoid a fourth pipeline stage for short FP8 reductions
                # where output traffic dominates.
                stages = 3 if a.dtype == torch.float8_e4m3fn and k < 4096 and n >= 2 * k else 4
                return (128, 256, 128, 8, stages, group, _WARP_SPECIALIZED)
            if k <= n and k < 4096 and (k <= 2048 or a.dtype == torch.int8):
                return (128, 128, 128, 4, 3, 8, _TMA)
            return (128, 256, 128, 8, 4, 8 if k > n else 16, _TMA)
        return (64, 128, 128, 4, 4, 8, _TMA)
    if m <= 32:
        return (16 if m <= 16 else 32, 64, 64, 4, 3, 1, _MASKED)
    if sm == 80:
        return (128, 128, 64, 4, 4, 8, _MASKED)
    # Keep shared memory within Ada/consumer Blackwell limits.
    return (64, 128, 64, 4, 3, 8, _MASKED)


# Optional process-local overrides. No file reads, searches, or timing in forward.
_settings = {}


def install(device, entries, merge=False):
    previous = _settings.get(device, {}) if merge else {}
    _settings[device] = {**previous, **entries}
    _linear_plans.clear()
    _quant_plans.clear()


def quant_key(x, integer, qmax, eps):
    return f"q:{x.dtype}:{int(integer)}:{qmax}:{eps}:{x.shape[0]}:{x.shape[1]}:{x.stride(0)}"


def _m_bin(m):
    if m <= 128:
        return triton.next_power_of_2(m)
    stride = 128 if m <= 1024 else 1024 if m <= 8192 else 8192
    return triton.cdiv(m, stride) * stride


def mm_keys(a, b, bias, dt):
    m, k = a.shape
    n = b.shape[1]
    fmt = f"{a.dtype}:{dt}:{bias.dtype if bias is not None else None}"
    layout = f"{a.stride()}:{b.stride()}:{a.data_ptr() % 16}:{b.data_ptr() % 16}"
    # Bin by shape class, orientation and tile residues. Never pad an operand.
    band = (_m_bin(m), n.bit_length(), k.bit_length(), k > n, m % 16, n % 128, k % 128, a.is_contiguous(), b.T.is_contiguous())
    return f"mm:{fmt}:{m}:{n}:{k}:{layout}", f"bucket:{fmt}:{band}"


def quant_options(k):
    base = default_quant(k)
    if k > 8192:
        return (base, (1, 8))
    if k > 2048:
        return tuple(dict.fromkeys((base, (1, 4), (1, 8), (1, 16), (2, 8))))
    return tuple(dict.fromkeys((base, (1, 4), (2, 4), (4, 8))))


def mm_options(base):
    # Candidate index is never trusted from disk. Recompute allowed configs
    # using actual alignment, SM, bias, compiler, and reduction length.
    bm, bn, bk, w, s, g, mode = base
    if mode == _SM120_FP8:
        candidates = [(128, 128, 128, 4, 2, group, mode) for group in (0, 1, 16, 32)]
        return tuple(dict.fromkeys((base, *candidates, (64, 128, 128, 4, 3, 8, mode))))
    if mode == _MASKED:
        return tuple(dict.fromkeys((base, (64, 64, 32, 4, 3, 4, _MASKED), (32, 64, 64, 4, 3, 4, _MASKED))))
    if mode == _WARP_SPECIALIZED:
        return (
            base,
            (128, 256, 128, 8, 4, 8 if g != 8 else 16, _WARP_SPECIALIZED),
            (128, 256, 128, 8, 3, 16, _WARP_SPECIALIZED),
            (128, 256, 128, 8, 4, 16, _TMA),
            (128, 256, 128, 8, 3, 16, _PERSISTENT_TMA),
        )
    return tuple(
        dict.fromkeys(
            (
                base,
                (bm, bn, bk, w, s, 8, _PERSISTENT_TMA),
                (128, 256, 128, 8, 4, 16, _PERSISTENT_TMA),
                (128, 256, 128, 8, 3, 16, _TMA),
                (128, 128, 128, 4, 5, 8, _TMA),
            )
        )
    )


def quant_config(x, integer, qmax, eps):
    k = x.shape[1]
    entries = _settings.get(x.device)
    if entries:
        value = entries.get(quant_key(x, integer, qmax, eps))
        if value in quant_options(k):
            return value
    return default_quant(k)


def mm_config(a, b, bias, dt):
    base = default_mm(a, b, bias)
    entries = _settings.get(a.device)
    if entries:
        exact, bucket = mm_keys(a, b, bias, dt)
        for key in (exact, bucket):
            value = entries.get(key)
            if value is not None and value in mm_options(base):
                return value
    return base
