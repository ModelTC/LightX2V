from importlib import import_module

import torch

from lightx2v_platform.base import global_var
from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER

_BACKEND_CACHE: dict[str, object] = {}


def get_qwen_image_dit_backend():
    """Return the platform-specific Qwen-Image DiT norm/RoPE backend module, or None."""
    if torch.compiler.is_compiling():
        return None
    platform_cls = PLATFORM_DEVICE_REGISTER.get(global_var.PLATFORM)
    backend_path = getattr(platform_cls, "qwen_image_dit_backend", None) if platform_cls is not None else None
    if not backend_path:
        return None
    mod = _BACKEND_CACHE.get(backend_path)
    if mod is None:
        mod = import_module(backend_path)
        _BACKEND_CACHE[backend_path] = mod
    return mod
