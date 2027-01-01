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


def prepare_noise(device):
    # Stage the two textures while the scene graph runs. Empty meshes must not
    # advance NumPy's generator, so commit the draws only when a texture is used.
    rng = np.random.RandomState(0)
    rng.set_state(np.random.get_state())
    staged = []
    for _ in range(2):
        noise = rng.rand(1024, 1024, 1).astype(np.float32) - 0.5
        staged.append((torch.from_numpy(noise).pin_memory().to(device, non_blocking=True), rng.get_state()))

    def encode(chw, normal):
        noise, state = staged[int(normal)]
        np.random.set_state(state)
        return pack(chw.contiguous(), noise, normal).cpu().numpy()

    return encode


def quantize(chw, normal):
    noise = np.random.rand(1024, 1024, 1).astype(np.float32) - 0.5
    d = torch.from_numpy(noise).to(chw.device)
    return pack(chw.contiguous(), d, normal).cpu().numpy()
