"""One SDXL request, with an optional MLU590 kernel for the null-text CFG branch."""

import ctypes
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def load_kernel():
    lib = ctypes.CDLL(str(Path(__file__).with_name("cfg.so")))
    fn = lib.cfg_merge
    ptr = ctypes.c_void_p
    fn.argtypes = [ptr, ptr, ptr, ctypes.c_int, ctypes.c_int, ptr]
    fn.restype = ctypes.c_int
    return fn


def merge(x, positive, bias):
    # x is a fresh BF16 residual from the preceding self-attention block.
    n, c = x.shape[1:]
    if (
        x.shape[0] != 2
        or (n, c) not in ((4096, 640), (1024, 1280))
        or positive.shape != (1, n, c)
        or bias.shape != (c,)
        or x.device.type != "mlu"
        or not all(t.is_contiguous() and t.dtype == torch.bfloat16 and t.device == x.device for t in (x, positive, bias))
    ):
        raise ValueError("Expected contiguous MLU BF16 SDXL residuals with one positive image")
    status = load_kernel()(x.data_ptr(), positive.data_ptr(), bias.data_ptr(), n, c, torch.mlu.current_stream(x.device).mlu_stream)
    if status:
        raise RuntimeError(f"SDXL CFG kernel launch failed ({status})")
    return x
