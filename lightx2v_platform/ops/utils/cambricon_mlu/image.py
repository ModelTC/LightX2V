"""MLU image operations and optional VGGT two-axis rotary embeddings."""

import ctypes
import os
from functools import lru_cache

import torch
import torch.nn.functional as F

from lightx2v_platform.ops.utils.image import interpolate, position_embedding

__all__ = ["interpolate", "position_embedding", "prepare_rope_2d", "apply_rope_2d"]


@lru_cache(maxsize=1)
def _load_kernel(path):
    if not os.path.isabs(path):
        raise ValueError("LIGHTX2V_VGGT_MLU_KERNEL requires an absolute path")
    kernel = ctypes.CDLL(path).launch_grid
    kernel.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_void_p]
    kernel.restype = ctypes.c_int
    return kernel


class _Grid:
    def __init__(self, kernel, cos, sin):
        self.tables = (cos, sin)
        self.kernel = kernel
        # The first 16 channels of each 32-channel spatial axis subtract.
        signed = sin.reshape(-1, 32).clone()
        signed[:, :16].neg_()
        self.table = torch.cat((cos.reshape(-1, 64), signed.view(-1, 64)), dim=1)
        self.token_first = os.environ.get("LIGHTX2V_VGGT_TOKEN_FIRST") == "1"

    def _rotate(self, x):
        n = self.table.size(0)
        if x.shape[-2:] != (16, 64) or x.numel() != n * 1024 or x.device != self.table.device or x.dtype != torch.float32:
            raise ValueError("Expected FP32 VGGT features matching the MLU grid")
        x = x.contiguous()
        y = torch.empty_like(x, dtype=torch.bfloat16)
        status = self.kernel(x.data_ptr(), self.table.data_ptr(), y.data_ptr(), n, torch.mlu.current_stream().mlu_stream)
        if status:
            raise RuntimeError(f"VGGT rotate_grid launch failed with CNRT error {status}")
        return y

    def prepare_qkv(self, weights, q, k, v):
        if v.dtype != torch.bfloat16 or q.requires_grad or k.requires_grad or weights.q_norm is None:
            tables = tuple(z.view(q.shape[0], 1, -1, 64) for z in self.tables)
            if weights.q_norm is not None:
                q, k = weights.q_norm.apply(q.float()), weights.k_norm.apply(k.float())
            q, k = apply_rope_2d(q, tables), apply_rope_2d(k, tables)
            return tuple(value.to(v.dtype).transpose(1, 2).contiguous() for value in (q, k, v))

        def transform(x, norm):
            if self.token_first:
                normalized = norm.apply(x.transpose(1, 2).float())
            else:
                normalized = norm.apply(x.float()).transpose(1, 2)
            return self._rotate(normalized)

        with torch.mlu.device(q.device):
            return transform(q, weights.q_norm), transform(k, weights.k_norm), v.transpose(1, 2).contiguous()


def prepare_rope_2d(positions, frequencies, batch, heads):
    frame = tuple(F.embedding(positions, table).flatten(-2).unsqueeze(1) for table in frequencies)
    path = os.environ.get("LIGHTX2V_VGGT_MLU_KERNEL")
    if (path and heads == 16 and frame[0].shape[-1] == 64
            and frame[0].device.type == "mlu" and frame[0].dtype == torch.float32
            and 0 < positions.numel() // 2 < 2**20):
        grid = _Grid(_load_kernel(path), *frame)
        return grid, grid
    shared = tuple(table.view(batch, 1, -1, table.size(-1)) for table in frame)
    return frame, shared


def apply_rope_2d(tokens, tables):
    cos, sin = tables
    first, second = tokens.unflatten(-1, (2, 2, -1)).unbind(-2)
    rotated = torch.stack((-second, first), dim=-2).flatten(-3)
    return tokens * cos + rotated * sin
