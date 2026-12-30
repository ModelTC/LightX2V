"""MLU image operations and optional VGGT inference kernels."""

import ctypes
import os
from functools import lru_cache

import torch

from lightx2v_platform.ops.utils import image as common
from lightx2v_platform.ops.utils.image import position_embedding, scale_residual

__all__ = ["RotaryEmbedding2D", "interpolate", "position_embedding", "scale_residual"]


@lru_cache(maxsize=1)
def _library(path):
    if not os.path.isabs(path):
        raise ValueError("LIGHTX2V_VGGT_MLU_KERNEL requires an absolute path")
    return ctypes.CDLL(path)


@lru_cache(maxsize=1)
def _load_kernel(path):
    kernel = _library(path).launch_grid
    kernel.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_void_p]
    kernel.restype = ctypes.c_int
    return kernel


# (channels, input width, output width) for the two 518px VGGT DPT heads.
_DPT_SIZES = {(256, 19, 37), (256, 37, 74), (256, 74, 148), (256, 148, 296), (128, 296, 518)}


@lru_cache(maxsize=1)
def _bilinear_kernel(path):
    # Older RoPE-only libraries remain valid.
    kernel = getattr(_library(path), "launch_bilinear", None)
    if kernel is not None:
        kernel.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        kernel.restype = ctypes.c_int
    return kernel


def _dpt_kernel(x, size):
    path = os.environ.get("LIGHTX2V_VGGT_MLU_KERNEL")
    if not path or x.device.type != "mlu" or x.dtype != torch.float32 or x.requires_grad or not x.is_contiguous(memory_format=torch.channels_last):
        return None
    batch, channels, height, width = x.shape
    if batch != 5 or height != width or size[0] != size[1] or (channels, width, size[0]) not in _DPT_SIZES:
        return None
    return _bilinear_kernel(path)


def interpolate(x, size=None, scale_factor=None, mode="bilinear", align_corners=True):
    size = common._output_size(x, size, scale_factor)
    kernel = _dpt_kernel(x, size) if mode == "bilinear" and align_corners else None
    if kernel is None:
        return common.interpolate(x, size=size, mode=mode, align_corners=align_corners)

    with torch.mlu.device(x.device):
        y = torch.empty((*x.shape[:2], *size), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
        status = kernel(x.data_ptr(), y.data_ptr(), x.shape[-1], size[0], x.shape[1], torch.mlu.current_stream().mlu_stream)
        if status:
            raise RuntimeError(f"VGGT DPT resize launch failed with CNRT error {status}")
        return y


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
            return self._rotate(norm(x.float()).transpose(1, 2))

        with torch.mlu.device(q.device):
            return transform(q, q_norm), transform(k, k_norm), v.transpose(1, 2).contiguous()
