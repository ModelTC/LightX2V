"""MLU590 texture packing. Inputs are original CHW FP32 dilation and CPU NumPy noise."""

import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch


@lru_cache(maxsize=1)
def kernel():
    lib = ctypes.CDLL(str(Path(__file__).with_name("texture.so")))
    fn = lib.sf_pack
    ptr = ctypes.c_void_p
    fn.argtypes = [ptr, ptr, ptr, ctypes.c_int, ctypes.c_int, ptr]
    fn.restype = ctypes.c_int
    return fn


def pack(chw, d, normal):
    if (
        chw.shape != (3, 1024, 1024)
        or chw.dtype != torch.float32
        or not chw.is_contiguous()
        or d.shape != (1024, 1024, 1)
        or d.dtype != torch.float32
        or not d.is_contiguous()
        or chw.device.type != "mlu"
        or d.device != chw.device
    ):
        raise ValueError("Expected contiguous MLU CHW FP32 image and matching dither")
    y = torch.empty((1024, 1024, 3), device=chw.device, dtype=torch.uint8)
    ret = kernel()(chw.data_ptr(), d.data_ptr(), y.data_ptr(), 1024**2, int(normal), torch.mlu.current_stream(chw.device).mlu_stream)
    if ret:
        raise RuntimeError(f"sf_pack launch failed: {ret}")
    return y


def torch_pack(chw, d, normal):
    x = chw.permute(1, 2, 0)
    if normal:
        d = d * ((x[..., 0] == 0.5) & (x[..., 1] == 0.5) & (x[..., 2] == 1.0)).unsqueeze(-1)
    return (256.0 * x + d).clamp_(0, 255).floor_().to(torch.uint8).contiguous()


def prepare_noise(device):
    # Draw in exactly the original order. Host work overlaps the queued scene graph.
    result = []
    for _ in range(2):
        noise = np.random.rand(1024, 1024, 1).astype(np.float32) - 0.5
        result.append(torch.from_numpy(noise).pin_memory().to(device, non_blocking=True))
    return lambda chw, normal: pack(chw.contiguous(), result[int(normal)], normal).cpu().numpy()


def quantize(chw, normal):
    noise = np.random.rand(1024, 1024, 1).astype(np.float32) - 0.5
    d = torch.from_numpy(noise).to(chw.device)
    return pack(chw.contiguous(), d, normal).cpu().numpy()
