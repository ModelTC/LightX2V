# SPDX-License-Identifier: Apache-2.0
import torch
import triton
import triton.language as tl
from torch_mlu_ops.triton.utils import get_total_core_num

from lightx2v_platform.ops.offload.template import TorchBlockOffload

_BUFFERS = {}


def stage_tensor(stream, name, source, capacity):
    # The next copy on this stream follows the kernel consuming the previous tile.
    buffers = _BUFFERS.setdefault(stream, {})
    buf = buffers.get(name)
    if buf is None or buf.numel() < capacity or buf.dtype != source.dtype:
        buf = torch.empty(capacity, dtype=source.dtype, device=stream.device)
        buffers[name] = buf
    return buf[: source.numel()].copy_(source, non_blocking=True)


def clear_staging_buffers(stream):
    _BUFFERS.pop(stream, None)


@triton.jit
def _expand_expert(src, dst, half: tl.constexpr, block: tl.constexpr):
    for i in range(tl.program_id(0), half // block, tl.num_programs(0)):
        offs = i * block + tl.arange(0, block)
        a = tl.load(src + offs).to(tl.int32)
        b = tl.load(src + half + offs).to(tl.int32)
        e = tl.load(src + 2 * half + offs).to(tl.int32)
        lo = ((a & 128) << 8) | (a & 127) | (((e & 15) + 109) << 7)
        hi = ((b & 128) << 8) | (b & 127) | (((e >> 4) + 109) << 7)
        tl.store(dst + offs, lo.to(tl.int16))
        tl.store(dst + half + offs, hi.to(tl.int16))


@triton.jit
def _restore_exceptions(indices, values, dst, count, block: tl.constexpr):
    for i in range(tl.program_id(0), tl.cdiv(count, block), tl.num_programs(0)):
        offs = i * block + tl.arange(0, block)
        valid = offs < count
        index = tl.load(indices + offs, valid, 0)
        val = tl.load(values + offs, valid, 0)
        tl.store(dst + index, val, valid)


def unpack_expert(blob, dst):
    stream = TorchBlockOffload.device_module(dst.device).current_stream(dst.device)
    payload, indices, values = blob
    buf = stage_tensor(stream, "payload", payload, payload.numel())
    cores = get_total_core_num()
    _expand_expert[(cores,)](buf, dst, payload.numel() // 3, 8192, num_warps=1, num_stages=2)
    if indices.numel():
        capacity = dst.numel() // 128
        ids = stage_tensor(stream, "indices", indices, capacity)
        exceptions = stage_tensor(stream, "values", values, capacity)
        grid = min(cores, triton.cdiv(indices.numel(), 256))
        _restore_exceptions[(grid,)](ids, exceptions, dst, indices.numel(), 256, num_warps=1, num_stages=1)
