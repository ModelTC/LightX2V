# SPDX-License-Identifier: Apache-2.0
"""Resolve optional MAGI-2 extensions once, before binding model classes and kernels."""

from importlib import import_module

from lightx2v_platform.base.global_var import PLATFORM
from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER

_module = getattr(PLATFORM_DEVICE_REGISTER[PLATFORM], "magi2_backend", None)
backend = import_module(_module) if _module else None


def select_kernel(default, name=None):
    """Bind an operator once, before torch.library registration or graph capture."""
    if backend is None:
        return default
    return getattr(backend.kernels, name or default.__name__)


def select_runner_method(default):
    """Bind platform-specific runner operations once at class definition."""
    return default if backend is None else getattr(backend.runner, default.__name__)


def configure(config: dict) -> None:
    """Validate platform-specific options before opening any checkpoint."""
    if backend is not None:
        backend.runner.configure(config)
    elif config.get("hybrid_host_offload") or config.get("dense_weight_sharding"):
        raise ValueError(f"Platform {PLATFORM!r} does not support these MAGI-2 memory options")
