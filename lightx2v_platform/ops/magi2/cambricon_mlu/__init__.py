# SPDX-License-Identifier: Apache-2.0
"""Load MAGI-2 components for Cambricon MLUs only when selected."""

from importlib import import_module

__all__ = ["kernels", "model", "runner", "weights"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    return import_module(f".{name}", __name__)
