import ctypes
from functools import lru_cache

import torch

from .grid import GridDecoder, kernel_path


@lru_cache
def _heads():
    path = kernel_path("metax_cuda", "trellis_heads.so")
    if not path.is_file():
        return None
    fn = ctypes.CDLL(str(path)).trellis_heads
    fn.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


class Trellis2Decoder(GridDecoder):
    backend = "torch_cached"
    device = "cuda"
    flat_attention = True

    def __init__(self):
        super().__init__()
        self.fn = _heads() if "C500" in torch.cuda.get_device_name() else None

    @property
    def heads(self):
        return self._prepare_heads if self.fn is not None else None

    def _prepare_heads(self, x, gq, gk=None, phase=None):
        packed = phase is not None
        n = x.shape[0]
        if not (
            x.is_cuda
            and x.device.index == torch.cuda.current_device()
            and 0 < n <= 65536
            and x.dtype == torch.bfloat16
            and x.shape == ((n, 3, 12, 128) if packed else (n, 12, 128))
            and gq.shape == (12, 128)
            and gq.dtype == torch.float32
            and all(a is None or (a.is_contiguous() and a.device == x.device and a.data_ptr() % 8 == 0) for a in (x, gq, gk, phase))
        ):
            return None
        if packed and (gk is None or gk.shape != gq.shape or gk.dtype != gq.dtype or phase.numel() != n * 64 or phase.dtype != torch.complex64):
            return None
        out = x.new_empty((3 if packed else 1, n, 12, 128))
        args = [a.data_ptr() if a is not None else None for a in (x, gq, gk, phase, None, out)]
        status = self.fn(*args, n, torch.cuda.current_stream(x.device).cuda_stream)
        if status:
            raise RuntimeError(f"MACA attention preparation failed with status {status}")
        return out.unbind(0) if packed else out[0]
