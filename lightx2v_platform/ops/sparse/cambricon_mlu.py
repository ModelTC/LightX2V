import ctypes
from functools import lru_cache

import torch

from .grid import GridDecoder, kernel_path


@lru_cache
def _stencil():
    path = kernel_path("cambricon_mlu", "trellis_stencil.so")
    if not path.is_file():
        return None
    fn = ctypes.CDLL(str(path)).launch_stencil
    fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


class Trellis2Decoder(GridDecoder):
    backend = "torch"
    device = "mlu"
    flat_attention = False

    def stencil(self, grid, keys, side):
        with torch.mlu.device(keys.device):
            fn = _stencil()
            if fn is None or "590" not in torch.mlu.get_device_name(keys.device.index):
                return super().stencil(grid, keys, side)
            # BANG gather expects byte offsets into the int32 grid.
            offsets = (keys * 4).contiguous()
            out = grid.new_empty((27, len(keys)))
            status = fn(grid.data_ptr(), offsets.data_ptr(), out.data_ptr(), len(keys), side, torch.mlu.current_stream().mlu_stream)
            if status:
                raise RuntimeError(f"MLU stencil launch failed with status {status}")
            return out
