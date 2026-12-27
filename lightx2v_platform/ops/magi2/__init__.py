"""Platform selection and reusable buffers for MAGI-2 operators."""

from importlib.util import find_spec
from math import prod

import torch

from lightx2v_platform.base.global_var import AI_DEVICE, PLATFORM

SWIGLU7_ALPHA = 1.702
SWIGLU7_LIMIT = 7.0
ROUTE_NORM_EPS = 1e-12

_BUFFERS = {}


def get_op(tensor, name):
    if tensor.device.type == AI_DEVICE:
        return getattr(_backend, name, None)
    return None


def staging_buffer(key, shape, dtype, device):
    buf = _BUFFERS.get(key)
    needed = prod(shape)
    if buf is None or buf.numel() < needed or buf.dtype != dtype or buf.device != device:
        buf = torch.empty(needed, dtype=dtype, device=device)
        _BUFFERS[key] = buf
    return buf[:needed].view(shape)


def clear_buffers():
    _BUFFERS.clear()
    if _backend is not None:
        _backend.clear_cache()


if PLATFORM == "cuda" and find_spec("triton") is not None:
    from . import cuda as _backend
elif PLATFORM == "cambricon_mlu" and find_spec("torch_mlu_ops") is not None and find_spec("triton") is not None:
    from . import cambricon_mlu as _backend
else:
    _backend = None
