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


def configure(config: dict) -> None:
    """Validate platform-specific options before opening any checkpoint."""
    if backend is not None:
        backend.config.configure(config)
    elif config.get("hybrid_host_offload") or config.get("dense_weight_sharding") or config.get("single_shot_release"):
        raise ValueError(f"Platform {PLATFORM!r} does not support these MAGI-2 memory options")
    elif "fp8-mate" in (config.get("dit_quant_scheme"), config.get("text_encoder_quant_scheme")):
        raise ValueError("MAGI-2 fp8-mate requires PLATFORM=musa")
