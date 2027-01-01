"""Optional CPU companion for the MLU UV backend. Shared-library calls are synchronous."""

import ctypes
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def _library():
    lib = ctypes.CDLL(str(Path(__file__).with_name("sf_geometry.so")))
    ptr = ctypes.c_void_p
    lib.sf_raster.argtypes = [ptr] * 3 + [ctypes.c_int] * 2
    lib.sf_raster.restype = ctypes.c_int
    return lib


def raster(uv, faces, resolution):
    n = faces.size(0)
    if not (
        resolution == 1024
        and uv.ndim == 2
        and uv.size(1) == 2
        and uv.dtype == torch.float32
        and faces.shape == (n, 3)
        and 0 < n < 2**24
        and uv.size(0) < 2**30
        and faces.dtype in (torch.int32, torch.int64)
        and uv.device.type == faces.device.type == "cpu"
    ):
        raise ValueError("Unexpected SF3D raster inputs")
    pos = uv.contiguous()
    indices = faces.int().contiguous()
    y = torch.empty((resolution, resolution, 4), dtype=torch.float32, device="cpu")
    status = _library().sf_raster(pos.data_ptr(), indices.data_ptr(), y.data_ptr(), n, len(pos))
    if status:
        raise ValueError(f"Raster inputs rejected with code {status}")
    return y
