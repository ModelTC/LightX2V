# SPDX-License-Identifier: Apache-2.0
"""Resolve optional MAGI-2 extensions once, before binding model classes and kernels."""

from importlib import import_module

from lightx2v_platform.base.global_var import PLATFORM
from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER

_module = getattr(PLATFORM_DEVICE_REGISTER[PLATFORM], "magi2_backend", None)
backend = import_module(_module) if _module else None


def get_extension(component, name, default=None):
    """A platform only needs to implement the operations it overrides."""
    return getattr(getattr(backend, component, None), name, default)


def uses_online_expert_quantization(scheme: str | None) -> bool:
    """Only routed experts are quantized when loading a regular BF16 checkpoint."""
    return scheme is not None and scheme == getattr(backend, "online_expert_scheme", None)


def select_kernel(default, name=None):
    """Bind an operator once, before torch.library registration or graph capture."""
    return get_extension("kernels", name or default.__name__, default)


def select_runner_method(default):
    """Bind platform-specific runner operations once at class definition."""
    return get_extension("runner", default.__name__, default)


def configure(config: dict) -> None:
    """Validate platform-specific options before opening any checkpoint."""
    layout = config.get("weight_layout")
    if layout is not None and layout not in get_extension("runner", "weight_layouts", ()):
        raise ValueError(f"Platform {PLATFORM!r} does not support MAGI-2 weight_layout={layout!r}")
    if config.get("hybrid_host_offload") and get_extension("offload", "StagedEventSlotManager") is None:
        raise ValueError(f"Platform {PLATFORM!r} does not support hybrid_host_offload")
    if config.get("dense_weight_sharding") and not get_extension("runner", "supports_dense_weight_sharding", False):
        raise ValueError(f"Platform {PLATFORM!r} does not support dense_weight_sharding")
    if config.get("moe_backend", "auto") != "auto" and config["moe_backend"] not in get_extension("runner", "moe_backends", ()):
        raise ValueError(f"Platform {PLATFORM!r} does not support moe_backend={config['moe_backend']!r}")
    if config.get("magi2_reference_precision") and not get_extension("runner", "supports_reference_precision", False):
        raise ValueError(f"Platform {PLATFORM!r} does not support magi2_reference_precision")
    if not get_extension("runner", "supports_quant_overrides", False):
        if config.get("magi2_moe_backend", "native") != "native" or config.get("magi2_moe_quant_ckpt") is not None:
            raise ValueError(f"Platform {PLATFORM!r} does not support this MAGI-2 MoE configuration")
        if config.get("attn_quant_scheme") not in (None, "Default") or config.get("magi2_attn_quant_ckpt") is not None:
            raise ValueError(f"Platform {PLATFORM!r} does not support this MAGI-2 attention quantization configuration")
    if backend is not None:
        backend.runner.configure(config)
