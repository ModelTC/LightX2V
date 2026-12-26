"""MetaX C500 texture padding and uint8 packing for the 1024px SF3D atlas."""

import ctypes
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

_LIBRARY = Path(__file__).with_name("atlas.so")


def available(device, config):
    if os.getenv("SF3D_METAX_PACK", "1") != "1" or device.type != "cuda" or not _LIBRARY.is_file():
        return False
    if config["bake_resolution"] != 1024 or config["foreground_ratio"] != 0.85 or not config["deterministic_algorithms"]:
        return False
    return "C500" in torch.cuda.get_device_name(device) and torch.cuda.get_device_properties(device).warp_size == 64


@lru_cache(maxsize=1)
def _library():
    lib = ctypes.CDLL(str(_LIBRARY))
    ptr = ctypes.c_void_p
    lib.atlas.argtypes = [ptr] * 7 + [ctypes.c_int, ctypes.c_int, ptr]
    lib.atlas.restype = ctypes.c_int
    lib.quant.argtypes = [ptr] * 3 + [ctypes.c_int, ptr]
    lib.quant.restype = ctypes.c_int
    return lib


def bake(image, mask, normal):
    """Run six direct-read iterations, then quantize on the same device stream."""
    if not (
        image.device.type == "cuda"
        and image.dtype == torch.float32
        and image.shape == (1, 3, 1024, 1024)
        and image.is_contiguous()
        and mask.device == image.device
        and mask.shape == (1, 1, 1024, 1024)
        and mask.dtype == torch.bool
        and mask.is_contiguous()
    ):
        raise ValueError("Expected a contiguous C500 FP32 atlas and matching boolean mask")

    with torch.cuda.device(image.device):
        lib = _library()
        stream = torch.cuda.current_stream(image.device).cuda_stream
        avg, a, b = [torch.empty_like(image) for _ in range(3)]
        m, n = [torch.empty_like(mask) for _ in range(2)]
        status = lib.atlas(*(x.data_ptr() for x in (image, mask, avg, a, b, m, n)), 6, 0, stream)
        if status:
            raise RuntimeError(f"MetaX SF3D atlas launch failed: {status}")

        # The sixth iteration writes b. Draw exactly once per texture in NumPy order.
        noise = torch.from_numpy(np.random.rand(1024, 1024, 1).astype(np.float32) - 0.5).to(image.device)
        out = torch.empty((1024, 1024, 3), dtype=torch.uint8, device=image.device)
        status = lib.quant(b.data_ptr(), noise.data_ptr(), out.data_ptr(), int(normal), stream)
        if status:
            raise RuntimeError(f"MetaX SF3D quantization failed: {status}")
        return out.cpu().numpy()
