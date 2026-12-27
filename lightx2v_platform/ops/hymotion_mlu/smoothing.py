"""Nine-frame, sigma=1 Markley rotation smoothing on MLU590."""

import ctypes
import os
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def _load_kernel():
    path = Path(__file__).with_name("libhymotion_smoothing.so")
    if not path.is_file():
        return None
    kernel = ctypes.CDLL(str(path)).launch_markley
    kernel.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    kernel.restype = ctypes.c_int
    return kernel


def smooth_quaternions(quats, reference):
    if (
        os.getenv("HYMOTION_MLU_SMOOTH", "1") == "0"
        or quats.dtype != torch.float32
        or quats.ndim != 4
        or quats.shape[2:] != (22, 4)
        or not quats.numel()
        or quats.numel() > 1 << 29
        or not torch.mlu.get_device_name(quats.device).startswith("MLU590")
    ):
        return reference(quats)
    kernel = _load_kernel()
    if kernel is None:
        return reference(quats)

    batch, frames = quats.shape[:2]
    with torch.mlu.device(quats.device):
        padded = torch.cat((quats[:, :1].expand(-1, 4, -1, -1), quats, quats[:, -1:].expand(-1, 4, -1, -1)), dim=1)
        src = padded.movedim(-1, 0).contiguous()
        result = torch.empty_like(quats, memory_format=torch.contiguous_format)
        retry = torch.empty(32, dtype=torch.int32, device=quats.device)
        stream = torch.mlu.current_stream().mlu_stream
        error = kernel(src.data_ptr(), result.data_ptr(), retry.data_ptr(), batch, frames, stream)
        if error:
            raise RuntimeError(f"HY-Motion Markley kernel launch failed with code {error}")
        # A small eigengap can amplify FP32 roundoff. Use the original FP64 solver in that case.
        if retry.cpu().any().item():
            return reference(quats)
        return result
