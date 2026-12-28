# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 extensions for Moore Threads. Load each component only when its caller is ready."""

from importlib import import_module

__all__ = ["config", "dense_sharding", "encoder", "kernels", "model", "offload", "runner", "transformer", "turbo_vae", "weights"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    return import_module(f".{name}", __name__)
