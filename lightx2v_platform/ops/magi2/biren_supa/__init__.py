# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 extensions for Biren BR166M. Load each component only when its caller is ready."""

from importlib import import_module

sequence_alignment = 16
cpu_coordinate_axes = True
supports_repeat_interleave = False
cpu_audio_vae = True
online_expert_scheme = "biren-w8a16-moe"

__all__ = ["kernels", "model", "offload", "runner", "turbo_vae", "weights"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    return import_module(f".{name}", __name__)
