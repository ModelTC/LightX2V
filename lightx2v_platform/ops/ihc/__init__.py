"""Optional platform-specific fused two-stream iHC backend dispatch."""

from importlib import import_module

import torch

from lightx2v_platform.base import global_var
from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER

_IHC_BACKEND_CACHE = {}


def get_ihc_backend():
    """Return the active platform's optional fused iHC accelerator, or ``None``."""
    if torch.compiler.is_compiling():
        return None
    platform_name = global_var.PLATFORM
    if platform_name is None:
        return None
    platform = PLATFORM_DEVICE_REGISTER.get(platform_name)
    backend = getattr(platform, "ihc_backend", None)
    if isinstance(backend, str):
        cached = _IHC_BACKEND_CACHE.get(backend)
        if cached is None:
            cached = import_module(backend)
            _IHC_BACKEND_CACHE[backend] = cached
        return cached
    return backend
