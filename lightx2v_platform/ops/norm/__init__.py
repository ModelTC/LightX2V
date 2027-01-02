from importlib import import_module

import torch

from lightx2v_platform.base import global_var
from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER


def get_flux2_dit_backend():
    """Return the platform-specific FLUX.2 DiT norm/SwiGLU backend module, or None."""
    if torch.compiler.is_compiling():
        return None
    platform_cls = PLATFORM_DEVICE_REGISTER.get(global_var.PLATFORM)
    backend_path = getattr(platform_cls, "flux2_dit_backend", None) if platform_cls is not None else None
    if not backend_path:
        return None
    return import_module(backend_path)
