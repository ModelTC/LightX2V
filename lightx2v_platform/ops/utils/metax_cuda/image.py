"""VGGT C500 inference. Request-local RoPE tables use the MLU patch's interface."""

import ctypes
import os
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from lightx2v_platform.ops.utils import image as common

interpolate = common.interpolate


@lru_cache(maxsize=1)
def _load(path):
    if not os.path.isabs(path):
        raise ValueError("LIGHTX2V_VGGT_METAX_KERNEL must be an absolute path")
    lib = ctypes.CDLL(path)
    for name, pointers, integers in (("rotate", 5, 2), ("up_nhwc", 4, 0), ("residual", 4, 1), ("project", 3, 0)):
        fn = getattr(lib, name)
        fn.argtypes = [ctypes.c_void_p] * pointers + [ctypes.c_int] * integers + [ctypes.c_void_p]
        fn.restype = ctypes.c_int
    return lib


def _library(x):
    path = os.getenv("LIGHTX2V_VGGT_METAX_KERNEL")
    if not path or not x.is_cuda or torch.is_grad_enabled() or "C500" not in torch.cuda.get_device_name(x.device):
        return None
    return _load(path)


def _launch(fn, tensors, *dims):
    device = tensors[0].device
    if not all(x.device == device and x.is_contiguous() for x in tensors):
        raise ValueError("C500 VGGT expects contiguous tensors on one device")
    with torch.cuda.device(device):
        status = fn(*(x.data_ptr() for x in tensors), *dims, torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError(f"C500 VGGT kernel {fn.__name__} failed with MACA status {status}")


def apply_rope_2d(tokens, tables):
    cos, sin = tables
    a, b = tokens.unflatten(-1, (2, 2, -1)).unbind(-2)
    return tokens * cos + torch.stack((-b, a), dim=-2).flatten(-3) * sin


class _Grid:
    def __init__(self, lib, frame):
        self.lib = lib
        self.frame = frame

    def prepare_qkv(self, weights, q, k, v):
        batch, heads, n, dim = q.shape
        norm = weights.q_norm is not None
        if norm:
            q, k = weights.q_norm.apply(q.float()), weights.k_norm.apply(k.float())
        cos, sin = self.frame
        if (norm and heads == 16 and dim == 64 and q.shape == k.shape == v.shape
                and q.dtype == k.dtype == torch.float32 and v.dtype == torch.bfloat16
                and batch * n * dim == cos.numel() and not (q.requires_grad or k.requires_grad)):
            out = torch.empty((2, batch, n, heads, dim), device=q.device, dtype=v.dtype)
            _launch(self.lib.rotate, (q.contiguous(), k.contiguous(), cos, sin, out), n, batch * n)
            return out[0], out[1], v.transpose(1, 2).contiguous()
        tables = tuple(t.view(batch, 1, n, dim) for t in self.frame)
        q, k = apply_rope_2d(q, tables), apply_rope_2d(k, tables)
        return tuple(t.to(v.dtype).transpose(1, 2).contiguous() for t in (q, k, v))


def prepare_rope_2d(positions, frequencies, batch, heads):
    # Frame and global blocks visit the same grid in the same flattened order.
    frame = tuple(F.embedding(positions, t).flatten(-2).unsqueeze(1) for t in frequencies)
    lib = _library(positions)
    if (lib and heads == 16 and 0 < positions.numel() // 2 < 2**20
            and all(t.shape[-1] == 64 and t.dtype == torch.float32 and t.is_contiguous() for t in frame)):
        grid = _Grid(lib, frame)
        return grid, grid
    return frame, tuple(t.view(batch, 1, -1, t.size(-1)) for t in frame)


@lru_cache(maxsize=8)
def _embedding(width, height, channels, aspect, dtype, device, ratio, stream):
    return common.position_embedding(width, height, channels, aspect, dtype, device, ratio)


def position_embedding(width, height, channels, aspect_ratio, dtype, device, ratio=0.1):
    if (os.getenv("LIGHTX2V_VGGT_METAX_KERNEL") and not torch.is_grad_enabled()
            and device.type == "cuda" and width == height == 37 and channels in (256, 512, 1024)):
        return _embedding(width, height, channels, aspect_ratio, dtype, device, ratio, torch.cuda.current_stream(device).cuda_stream)
    return common.position_embedding(width, height, channels, aspect_ratio, dtype, device, ratio)


@lru_cache(maxsize=4)
def _axes(device, stream):
    e = common.position_embedding(518, 518, 128, 1.0, torch.float32, device, 0.1)
    axes = torch.cat((e[:64, 0, :], e[64:, :, 0])).T.contiguous()
    coords = torch.arange(518, dtype=torch.float32, device=device) * (295 / 517)
    return axes, coords


def resize_with_position(x, size, aspect):
    if x.shape != (5, 128, 296, 296) or size != (518, 518) or aspect != 1.0 or x.dtype != torch.float32:
        return None
    lib = _library(x)
    if lib is None:
        return None
    axes, coords = _axes(x.device, torch.cuda.current_stream(x.device).cuda_stream)
    out = x.new_empty((5, 518, 518, 128))
    _launch(lib.up_nhwc, (x.permute(0, 2, 3, 1).contiguous(), axes, coords, out))
    return out.permute(0, 3, 1, 2)


def scale_residual(x, y, gamma):
    if (x.shape != y.shape or x.shape[-1] != 1024 or gamma.shape != (1024,)
            or not 0 < x.numel() // 1024 < 2**20 or x.dtype != torch.float32
            or gamma.dtype != torch.float32 or y.dtype != torch.bfloat16
            or not all(t.is_contiguous() for t in (x, y, gamma))):
        return None
    lib = _library(x)
    if lib is None:
        return None
    out = torch.empty_like(x)
    _launch(lib.residual, (x, y, gamma, out), x.numel() // 1024)
    return out


def unproject(depth, extrinsic, intrinsic):
    if (depth.shape != (1, 5, 518, 518, 1) or depth.dtype != torch.float32
            or extrinsic.shape != (5, 3, 4) or intrinsic.shape != (5, 3, 3)
            or intrinsic.dtype != np.float32 or extrinsic.dtype != np.float32
            or np.any(intrinsic[:, [0, 1], [1, 0]])):
        return None
    lib = _library(depth)
    if lib is None:
        return None
    rotation = extrinsic[:, :, :3].transpose(0, 2, 1)
    params = np.empty((5, 16), np.float64)
    params[:, :4] = intrinsic[:, [0, 1, 0, 1], [2, 2, 0, 1]]
    mat = params[:, 4:].reshape(5, 3, 4)
    mat[:, :, :3] = rotation
    mat[:, :, 3:] = -np.matmul(rotation, extrinsic[:, :, 3:])
    out = torch.empty((5, 518, 518, 3), device=depth.device, dtype=torch.float64)
    _launch(lib.project, (depth.reshape(-1).contiguous(), torch.from_numpy(params.flatten()).to(depth.device), out))
    return out.cpu().numpy()
