"""Optional platform-specific fused norm/modulation backend dispatch."""

from importlib import import_module

import torch

from lightx2v_platform.base import global_var
from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER

_WAN_LAYERNORM_MODULATE_BACKEND_CACHE = {}


def get_wan_layernorm_modulate_backend():
    """Return the active platform's optional Wan fused LayerNorm+Modulate accelerator, or ``None``."""
    if torch.compiler.is_compiling():
        return None
    platform_name = global_var.PLATFORM
    if platform_name is None:
        return None
    platform = PLATFORM_DEVICE_REGISTER.get(platform_name)
    backend = getattr(platform, "wan_layernorm_modulate_backend", None)
    if isinstance(backend, str):
        cached = _WAN_LAYERNORM_MODULATE_BACKEND_CACHE.get(backend)
        if cached is None:
            cached = import_module(backend)
            _WAN_LAYERNORM_MODULATE_BACKEND_CACHE[backend] = cached
        return cached
    return backend
