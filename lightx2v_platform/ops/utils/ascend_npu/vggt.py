"""Ascend-only VGGT inference. The caller owns the grid for exactly one request."""
import ctypes
from functools import lru_cache
import os

import torch
import torch.nn.functional as F
import torch_npu

from lightx2v_platform.ops.utils.image import make_sincos_pos_embed


def apply_rope_2d(tokens, tables):
    # Same axis order and arithmetic as the MLU / MetaX shared-table fallback.
    cos, sin = tables
    a, b = tokens.unflatten(-1, (2, 2, -1)).unbind(-2)
    return tokens * cos + torch.stack((-b, a), dim=-2).flatten(-3) * sin


def shared_tables(positions, frequencies, batch, heads):
    frame = tuple(F.embedding(positions, t).flatten(-2).unsqueeze(1) for t in frequencies)
    return frame, tuple(t.view(batch, 1, -1, t.size(-1)) for t in frame)


class _Grid:
    def __init__(self, frame):
        # 16 heads, two independent rotations per head. Flattening frames preserves token order.
        self.tables = tuple(t.reshape(1, -1, 2, 32).repeat(1, 1, 16, 1) for t in frame)

    def prepare_qkv(self, weights, q, k, v):
        def rotate(x, norm):
            x = x.transpose(1, 2)
            if norm is not None:
                x = norm.apply(x.float())
            flat = x.float().reshape(1, -1, 32, 32)
            y = torch_npu.npu_rotary_mul(flat, *self.tables, rotary_mode="half")
            return y.view_as(x).to(v.dtype).contiguous()

        return rotate(q, weights.q_norm), rotate(k, weights.k_norm), v.transpose(1, 2).contiguous()


def prepare_rope_2d(positions, frequencies, batch, heads):
    frame, global_grid = shared_tables(positions, frequencies, batch, heads)
    if (heads == 16 and positions.device.type == "npu" and not torch.is_grad_enabled()
            and 0 < positions.numel() // 2 <= 6870
            and all(t.size(-1) == 64 and t.dtype == torch.float32 for t in frame)):
        grid = _Grid(frame)
        return grid, grid
    return frame, global_grid


def vggt_attention(q, k, v):
    # Only the two validated sequence layouts of five-view DINO and the aggregator.
    if (torch.is_grad_enabled() or q.device.type != "npu" or q.shape not in ((5, 1374, 16, 64), (1, 6870, 16, 64))
            or not (q.shape == k.shape == v.shape and q.dtype == k.dtype == v.dtype == torch.bfloat16)):
        return None
    return torch_npu.npu_fusion_attention(q, k, v, 16, input_layout="BSND", scale=0.125, keep_prob=1.0)[0]


# Maps input width to output width, output rows per tile and source rows per tile.
_SPEC = {148: (296, 8, 6), 296: (518, 4, 4)}


def _coordinates(w, out, device):
    z = torch.arange(out, device=device, dtype=torch.float32) * ((w - 1) / (out - 1))
    lo = z.floor().int()
    return lo, (lo + 1).clamp_max(w - 1), z - lo.float()


def _grouped(x, w, out):
    # Portable fallback within the Ascend backend when no Ascend C library is supplied.
    block = 2368 // w
    if x.shape[0] * x.shape[1] * out % block:
        return None
    lo, hi, wt = _coordinates(w, out, x.device)
    top, bottom = x.index_select(-2, lo), x.index_select(-2, hi)
    rows = top + (bottom - top) * wt.view(1, 1, out, 1)
    del top, bottom
    groups = rows.view(-1, block * w)
    offsets = torch.arange(block, device=x.device, dtype=torch.int32)[:, None] * w

    def columns(index):
        return groups.index_select(1, (offsets + index).flatten()).view(*x.shape[:2], out, out)

    left, right = columns(lo), columns(hi)
    return left + (right - left) * wt.view(1, 1, 1, out)


@lru_cache(maxsize=1)
def _library(path):
    if not os.path.isabs(path):
        raise ValueError("LIGHTX2V_VGGT_ASCEND_KERNEL must be an absolute path")
    fn = ctypes.CDLL(path).launch
    fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_uint32, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    fn.restype = None
    return fn


@lru_cache(maxsize=8)
def _plan(w, device, fused, stream):
    out, rows, height = _SPEC[w]
    lo, hi, wt = _coordinates(w, out, device)

    def pack(a, b, c):
        # Bit-preserving storage: byte offsets as uint32, then weights as FP32.
        return torch.stack([a.contiguous().view(torch.float32), b.contiguous().view(torch.float32), c], dim=-2).contiguous()

    stride = torch.arange(rows, device=device, dtype=torch.int32)[:, None] * w
    xp = pack(((stride + lo) * 4).flatten(), ((stride + hi) * 4).flatten(), wt.repeat(rows))
    n = (out + rows - 1) // rows
    ids = torch.arange(n * rows).clamp_max(out - 1).view(n, rows)
    base = ((ids[:, 0] * (w - 1)) // (out - 1)).clamp_max(w - height)[:, None]

    def offsets(pos):
        a = pos.cpu()[ids] - base
        if a.min() < 0 or a.max() >= height:
            raise ValueError("Stripe outside input buffer")
        return ((a[:, :, None] * w + torch.arange(w)) * 4).int().flatten(1)

    yp = pack(offsets(lo), offsets(hi), wt.cpu()[ids].repeat_interleave(w, dim=1)).to(device)
    waves = None
    if fused:
        # Square grid: X and Y channels share one table. Pad for 32-byte loads and the final two rows.
        edge = (1.0 / (2 ** 0.5)) * (out - 1) / out
        z = torch.linspace(-edge, edge, out, dtype=torch.float32)
        wave = (make_sincos_pos_embed(64, z) * 0.1).T.contiguous()
        waves = F.pad(wave, (0, 2)).to(device)
        cols = torch.arange(out, dtype=torch.int32).repeat(rows)
        lines = torch.arange(rows, dtype=torch.int32).repeat_interleave(out)
        extra = torch.stack((cols, lines)) * 4
        xp = torch.cat((xp, extra.view(torch.float32).to(device)))
    return xp, yp, waves


def _launch(x, w, out, fused, path):
    kernel = _library(path)
    stream = torch.npu.current_stream(x.device)
    xp, yp, waves = _plan(w, x.device, fused, stream.npu_stream)
    y = x.new_empty((*x.shape[:2], out, out))
    # Drain torch_npu's queued work before enqueuing directly on this same stream.
    stream.synchronize()
    kernel(x.data_ptr(), y.data_ptr(), xp.data_ptr(), yp.data_ptr(), waves.data_ptr() if fused else None,
           x.shape[0] * x.shape[1], w, 48, stream.npu_stream)
    return y


def resize(x, size, fused=False):
    if (x.ndim != 4 or x.device.type != "npu" or torch.is_grad_enabled() or x.dtype != torch.float32
            or not x.is_contiguous() or not 0 < x.shape[0] * x.shape[1] <= 1280):
        return None
    h, w = x.shape[-2:]
    if (w not in _SPEC or h != w or tuple(size) != (_SPEC[w][0],) * 2
            or (fused and (w != 296 or x.shape[1] != 128))):
        return None
    out = _SPEC[w][0]
    path = os.getenv("LIGHTX2V_VGGT_ASCEND_KERNEL")
    if (path and torch.npu.current_device() == x.device.index and torch.npu.get_device_name(x.device) == "Ascend910B2C"
            and torch_npu.get_npu_format(x) in (0, 2) and x.data_ptr() % 32 == 0):
        return _launch(x, w, out, fused, path)
    return None if fused else _grouped(x, w, out)


def resize_with_position(x, size, aspect):
    return resize(x, size, fused=True) if aspect == 1.0 else None
