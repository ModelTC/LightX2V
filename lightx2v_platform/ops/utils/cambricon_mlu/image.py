"""MLU image operations and optional VGGT two-axis rotary embeddings."""

import ctypes
import os
from functools import lru_cache

import torch

from lightx2v_platform.ops.utils import image as common
from lightx2v_platform.ops.utils.image import interpolate, position_embedding, scale_residual

__all__ = ["RotaryEmbedding2D", "interpolate", "position_embedding", "scale_residual"]


@lru_cache(maxsize=1)
def _load_kernel(path):
    if not os.path.isabs(path):
        raise ValueError("LIGHTX2V_VGGT_MLU_KERNEL requires an absolute path")
    kernel = ctypes.CDLL(path).launch_grid
    kernel.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_void_p]
    kernel.restype = ctypes.c_int
    return kernel


class RotaryEmbedding2D(common.RotaryEmbedding2D):
    def __init__(self, positions, frequencies):
        super().__init__(positions, frequencies)
        self.kernel = None
        path = os.environ.get("LIGHTX2V_VGGT_MLU_KERNEL")
        if not path or positions.device.type != "mlu" or self.cos.shape[-1] != 64 or self.cos.dtype != torch.float32 or not 0 < positions.numel() // 2 < 2**20:
            return
        self.kernel = _load_kernel(path)
        # The first 16 channels of each 32-channel spatial axis subtract.
        signed = self.sin.reshape(-1, 32).clone()
        signed[:, :16].neg_()
        self.table = torch.cat((self.cos.reshape(-1, 64), signed.view(-1, 64)), dim=1)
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

    def prepare_qkv(self, q, k, v, q_norm, k_norm):
        if self.kernel is None or q.shape[1] != 16 or v.dtype != torch.bfloat16 or q.requires_grad or k.requires_grad:
            return super().prepare_qkv(q, k, v, q_norm, k_norm)

        def transform(x, norm):
            if self.token_first:
                normalized = norm(x.transpose(1, 2).float())
            else:
                normalized = norm(x.float()).transpose(1, 2)
            return self._rotate(normalized)

        with torch.mlu.device(q.device):
            return transform(q, q_norm), transform(k, k_norm), v.transpose(1, 2).contiguous()
