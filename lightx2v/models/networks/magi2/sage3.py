# SPDX-License-Identifier: Apache-2.0
"""Dense SM120 NVFP4 attention with grouped query heads and attention sinks."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .nvfp4 import _pack

try:
    import sageattn3_lse_cuda
except ImportError:
    sageattn3_lse_cuda = None


@triton.jit
def _pack_for_sage(src, dst, scale, ncols, stride_r, stride_c, KEY: tl.constexpr, CANDIDATES: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    # The SM120 kernel consumes K with its two groups of four row pairs exchanged.
    if KEY:
        r = (rows // 32) * 32 + (rows % 32 // 8) * 2 + (rows % 8 // 2) * 8 + rows % 2
    else:
        r = rows
    col0 = tl.program_id(1) * BK
    values = tl.load(src + r[:, None] * stride_r + (col0 + tl.arange(0, BK))[None, :] * stride_c)
    packed, sf = _pack(values, BM, BK, 1.0, SEARCH=True, CANDIDATES=CANDIDATES)
    tl.store(dst + rows[:, None] * (ncols // 2) + (col0 // 2 + tl.arange(0, BK // 2))[None, :], packed)

    # Write the packed E4M3 scale tiles in Sage3's 64-row order.
    col = col0 // 16 + tl.arange(0, BK // 16)
    srow = (rows // 64) * 64 * (ncols // 16) + (rows % 64 // 16) * 4 + (rows % 16) * 16
    scol = (col // 4) * 256 + col % 4
    tl.store(scale + srow[:, None] + scol[None, :], sf)


def _quantize(x, *, key=False, candidates=127):
    rows, cols = x.shape
    payload = x.new_empty((1, 1, rows, cols // 2), dtype=torch.uint8)
    scales = x.new_empty((1, 1, rows, cols // 16), dtype=torch.float8_e4m3fn)
    _pack_for_sage[(rows // 16, cols // 128)](x, payload, scales, cols, *x.stride(), key, candidates, 16, 128)
    return payload, scales


def _pad(x):
    return F.pad(x, (0, 0, 0, -x.size(0) % 128)).contiguous()


@triton.jit
def _center_q(q, smooth, means, x_raw, used, padded, offset, stride_t, stride_h, stride_d):
    # Every group of 128 queries belongs to one head, including its zero-padded tail.
    tile = tl.program_id(0)
    start = offset + tile * 128
    head = start // padded
    row = start % padded + tl.arange(0, 128)
    col = tl.arange(0, 128)
    ptr = q + row[:, None].to(tl.int64) * stride_t + head * stride_h + col[None, :] * stride_d
    x = tl.load(ptr, mask=row[:, None] < used, other=0.0)
    dst = (tile * 128 + tl.arange(0, 128))[:, None] * 128 + col[None, :]
    if x_raw is not None:
        tl.store(x_raw + dst, x)
    mean = tl.sum(x, 0) / 128
    tl.store(means + tile * 128 + col, mean)
    tl.store(smooth + dst, x - mean[None, :])


@triton.jit
def _scatter(y, factors, out, used, padded, offset, ot, oh, od, BM: tl.constexpr):
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    head = (offset + i) // padded
    row = (offset + i) % padded
    col = tl.arange(0, 128)
    values = tl.load(y + i[:, None] * 128 + col[None, :])
    if factors is not None:
        values = values * tl.load(factors + i)[:, None]
    dst = out + row[:, None].to(tl.int64) * ot + head[:, None] * oh + col[None, :] * od
    tl.store(dst, values, mask=row[:, None] < used)


def prepare_kv(key, value, candidates):
    km = key.mean(0)
    kp = _pad(key - km)
    ki, ks = _quantize(kp, key=True, candidates=candidates)
    vi, vs = _quantize(_pad(value).T, candidates=candidates)
    return km, kp, ki, ks, vi, vs


def sage3_with_sinks(q, k, v, sinks, used_tokens, softmax_scale, *, use_flashinfer=False, candidates=127, packed_kv=None, waves=1):
    """Pack KV once per group and schedule the group's Q tiles together."""
    if torch.cuda.get_device_capability(q.device) != (12, 0) or q.size(-1) != 128:
        raise ValueError("MAGI-2 NVFP4 attention requires SM120 and head_dim=128")
    if use_flashinfer:
        from flashinfer import nvfp4_attention_sm120_fwd
    elif sageattn3_lse_cuda is None:
        raise ImportError("MAGI-2 sage_attn3 requires the extension built by scripts/magi2/build_sage3_lse.py")
    used = used_tokens if 0 < used_tokens <= q.size(0) else q.size(0)
    out = torch.empty_like(q)
    out[used:].zero_()
    if used == 0:
        return out
    heads_per_group = q.size(1) // k.size(1)
    padded = triton.cdiv(used, 128) * 128
    total = padded * heads_per_group
    # Bound the FP32 correction matrix by the requested number of waves.
    step = min(total, torch.cuda.get_device_properties(q.device).multi_processor_count * 128 * waves)
    if sinks is not None:
        sinks = sinks.float().flatten().repeat_interleave(padded // 128)
    smooth = q.new_empty((step, 128))
    x_raw = torch.empty_like(smooth) if sinks is not None else None
    means = q.new_empty((step // 128, 128))
    for group in range(k.size(1)):
        km, kp, ki, ks, vi, vs = packed_kv if packed_kv is not None else prepare_kv(k[:used, group], v[:used, group], candidates)
        for start in range(0, total, step):
            length = min(step, total - start)
            offset = group * total + start
            tiles = length // 128
            _center_q[(tiles,)](q, smooth, means, x_raw, used, padded, offset, *q.stride())
            qi, qs = _quantize(smooth[:length], candidates=candidates)
            delta = torch.mm(means[:tiles], kp.T, out_dtype=torch.float32)[None, None]
            if use_flashinfer:
                y, lse = nvfp4_attention_sm120_fwd(qi, ki, vi, qs, ks, vs, delta, sm_scale=softmax_scale, unpadded_k_len=used, out_dtype=q.dtype)
            else:
                y, lse = sageattn3_lse_cuda.fwd(qi, ki, vi, qs, ks, vs, delta, used, None, softmax_scale, False, True, q.dtype == torch.bfloat16)
            del delta
            factors = None
            if sinks is not None:
                # Undo the shift to every logit caused by subtracting the key mean.
                log_z = lse.view(-1).add((x_raw[:length] @ km).float(), alpha=softmax_scale)
                block = offset // 128
                factors = torch.sigmoid(log_z.view(-1, 128) - sinks[block : block + tiles, None])
            _scatter[(length // 16,)](y, factors, out, used, padded, offset, *out.stride(), 16)
    return out
