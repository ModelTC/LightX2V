"""Optional platform-specific RoPE backend dispatch."""

from importlib import import_module

import torch

from lightx2v_platform.base import global_var
from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER

_REAL_ROPE_BACKEND_CACHE = {}


def get_real_rope_backend():
    """Return the active platform's optional real-RoPE accelerator, or ``None``."""
    if torch.compiler.is_compiling():
        return None
    platform_name = global_var.PLATFORM
    if platform_name is None:
        return None
    platform = PLATFORM_DEVICE_REGISTER.get(platform_name)
    backend = getattr(platform, "real_rope_backend", None)
    if isinstance(backend, str):
        cached = _REAL_ROPE_BACKEND_CACHE.get(backend)
        if cached is None:
            module_name, attr_name = backend.rsplit(".", 1)
            cached = getattr(import_module(module_name), attr_name)
            _REAL_ROPE_BACKEND_CACHE[backend] = cached
        return cached
    return backend
