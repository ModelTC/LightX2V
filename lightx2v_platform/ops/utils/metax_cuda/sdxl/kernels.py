"""Serial inference on the current MACA stream. Never cast weights to BF16 for LN."""

import ctypes as C
from pathlib import Path

import torch
import torch.nn.functional as F


def _load(name, symbol, pointers):
    fn = getattr(C.CDLL(str(Path(__file__).with_name(name + ".so"))), symbol)
    fn.argtypes = [C.c_void_p] * pointers + [C.c_int, C.c_int, C.c_void_p]
    fn.restype = C.c_int
    return fn


_gate = _load("geglu", "cfg_gate", 2)
_norm = _load("resln", "addnorm", 6)


def _aligned(x, *args):
    return (
        x.is_cuda and x.device.index == torch.cuda.current_device() and not torch.is_grad_enabled() and all(t.device == x.device and t.is_contiguous() and t.data_ptr() % 16 == 0 for t in (x, *args))
    )


def geglu(y):
    if y.shape not in ((2, 4096, 5120), (2, 1024, 10240)) or y.dtype != torch.bfloat16 or not _aligned(y):
        value, gate = y.chunk(2, -1)
        return value * F.gelu(gate)
    batch, length, width = y.shape
    out = y.new_empty((batch, length, width // 2))
    code = _gate(y.data_ptr(), out.data_ptr(), batch * length, width // 2, torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError(f"MACA GEGLU launch failed ({code})")
    return out


def residual_norm(x, delta, norm):
    w, b = norm._get_actual_weight(), norm._get_actual_bias()
    if (
        x.shape in ((2, 1024, 1280), (2, 4096, 640))
        and delta.shape == x.shape
        and x.dtype == delta.dtype == torch.bfloat16
        and w is not None
        and b is not None
        and w.shape == b.shape == (x.size(-1),)
        and w.dtype == b.dtype == torch.float32
        and norm.eps == 1e-5
        and _aligned(x, delta, w, b)
    ):
        z, y = torch.empty_like(x), torch.empty_like(x)
        code = _norm(*(t.data_ptr() for t in (x, delta, w, b, z, y)), x.size(0) * x.size(1), x.size(2), torch.cuda.current_stream().cuda_stream)
        if code:
            raise RuntimeError(f"MACA residual LayerNorm launch failed ({code})")
        return z, y
    z = x + delta
    return z, norm.apply(z)
