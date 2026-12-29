# SPDX-License-Identifier: Apache-2.0
"""Opt-in MiniMax-H3 BF16 attention and panel output for ROCm gfx1151."""

import math
import struct
from functools import lru_cache
from pathlib import Path

import torch
from loguru import logger

_RATES = (0.34, 0.18, 0.14, 0.11)
_TAILS = (0.32, 0.22, 0.20, 0.18)


@lru_cache(maxsize=32)
def _kernel(device, name, rows=0, sparse=False):
    # Compile row-specialized attention once per device. The two auxiliary
    # kernels are shape independent and share the same source file.
    try:
        source = Path(__file__).with_suffix(".hip").read_text(encoding="utf-8")
        if rows:
            source = f"#define H3_ROWS {rows}\n#define SPARSE {int(sparse)}\n" + source
        return torch.cuda._compile_kernel(source, name, nvcc_options=["-O3", "-ffp-contract=off"])
    except (OSError, RuntimeError, AttributeError) as error:
        logger.warning(f"MiniMax-H3 HIPRTC attention unavailable: {error}")
        return None


def _selection(n, scheduler, ref2av=True):
    """Ref2AV budgets the generated video separately. I2AV and FL2AV budget the entire sequence."""
    step = scheduler.step_index
    video = scheduler.layout.video_indices.numel()
    conditions = scheduler.num_condition_video_rows
    if not 0 <= step < len(_RATES) or not 0 <= conditions <= video <= n:
        return None
    prefix = (n - video + conditions + 63) // 64
    blocks = (n + 63) // 64
    # Keep the entire conditioning prefix and up to five local blocks.
    # Round the two budgets separately to preserve the four-step schedule.
    if ref2av:
        slots = prefix + max(5, math.ceil((blocks - prefix) * _RATES[step]))
        main = prefix + max(5, round((slots - prefix) * (1 - _TAILS[step])))
    else:
        slots = max(prefix + 5, math.ceil(blocks * _RATES[step]))
        main = max(prefix + 5, round(slots * (1 - _TAILS[step])))
    if slots >= blocks:
        return None
    return prefix, slots, main


def _pool(x):
    # Keep the original reduction shape for complete blocks. The last
    # partial block uses zero padding and the same divisor of 64.
    whole, tail = divmod(x.shape[0], 64)
    pooled = x[: whole * 64].view(whole, 64, 56, 128).mean(1)
    if tail:
        last = torch.nn.functional.pad(x[whole * 64 :], (0, 0, 0, 0, 0, 64 - tail))
        pooled = torch.cat((pooled, last.mean(0, keepdim=True)))
    return pooled.transpose(0, 1).contiguous()


def _order(q, k, prefix, slots, main, seed, sort):
    scores = torch.bmm(_pool(q), _pool(k).transpose(1, 2))
    heads, blocks, _ = scores.shape
    ix = torch.arange(blocks, device=q.device)
    # Preserve conditioning and a two-block neighborhood on either side.
    scores.masked_fill_((ix[None, :] < prefix) | ((ix[:, None] - ix[None, :]).abs() <= 2), torch.inf)
    primary = scores.topk(main, dim=-1, sorted=False).indices
    del scores
    if slots == main:
        return primary.int().sort(dim=-1).values.contiguous(), 0.0

    # Sample without replacement with a private generator. Sort the two
    # groups independently to fix the order of the online softmax.
    generator = torch.Generator(device=q.device).manual_seed(seed)
    rnd = torch.rand((heads, blocks, blocks), device=q.device, generator=generator, dtype=torch.float32)
    rnd.scatter_(2, primary, -1.0)
    secondary = rnd.topk(slots - main, dim=-1, sorted=False).indices
    del rnd
    order = q.new_empty((heads, blocks, slots), dtype=torch.int32)
    sort(grid=(heads * blocks, 1, 1), block=(128, 1, 1), args=[primary.contiguous(), secondary.contiguous(), order, main, slots])
    return order, math.log2((blocks - main) / (slots - main))


def _rows(kernel, q, k, v, out, start, end, order=None, main=0, bias=0.0):
    slots = 0 if order is None else order.shape[2]
    # Pass the float as a 32-bit word to avoid launcher-dependent scalar widths.
    bias_bits = struct.unpack("i", struct.pack("f", bias))[0]
    for first in range(start, end, 16384):
        count = (min(end - first, 16384) + 63) // 64
        args = [q, k, v, out, k if order is None else order, first, slots, main, bias_bits]
        kernel(grid=(count, 56, 1), block=(128, 1, 1), args=args)


def attention(q, k, v, scheduler, layer, sparse=False, ref2av=True):
    """Return BF16 projection panels for [N, 56, 128] inputs, or None for fallback.

    The storage shape is [round_up(N, 128), 7168], with logical layout
    [row_block, head * 8 + channel_block, row_in_block, channel_in_block].
    The opt-in sparse approximation applies only to layers 2 through 47
    of the four-step schedule. Prefix queries always attend to all keys.
    """
    if not torch.version.hip or torch.is_grad_enabled() or torch.compiler.is_compiling() or not q.is_cuda:
        return None
    if q.ndim != 3 or q.shape[1:] != (56, 128) or not 8192 <= q.shape[0] <= 120000:
        return None
    if any(x.shape != q.shape or x.device != q.device or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 32 for x in (q, k, v)):
        return None
    if torch.cuda.get_device_properties(q.device).gcnArchName.split(":")[0] != "gfx1151":
        return None

    n = q.shape[0]
    # At most 1875 blocks. Both sorted sets fit the kernel's 2048-bit
    # bitmaps, and every tensor index fits a signed 32-bit integer.
    blocks = (n + 63) // 64
    budget = _selection(n, scheduler, ref2av) if sparse and 2 <= layer < 48 else None

    with torch.cuda.device(q.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        pack = _kernel(q.device, "kv16")
        dense = _kernel(q.device, "attn", n)
        if pack is None or dense is None:
            return None
        split = n
        if budget is not None:
            prefix, slots, main = budget
            selected = _kernel(q.device, "attn", n, True)
            sort = _kernel(q.device, "sortset")
            if selected is None or sort is None:
                return None
            order, bias = _order(q, k, prefix, slots, main, 42 + scheduler.step_index * 100 + layer, sort)
            split = prefix * 64

        out = q.new_empty((((n + 127) // 128) * 128, 7168))
        if n % 128:
            out.view(-1, 448, 128, 16)[-1, :, n % 128 :, :].zero_()
        keys = q.new_empty((56, blocks * 64, 128))
        values = torch.empty_like(keys)
        pack(grid=(blocks * 4 * 56, 1, 1), block=(256, 1, 1), args=[k, v, keys, values, n])
        _rows(dense, q, keys, values, out, 0, split)
        if budget is not None:
            _rows(selected, q, keys, values, out, split, n, order, main, bias)
        return out
