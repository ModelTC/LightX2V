# SPDX-License-Identifier: Apache-2.0
"""Resolve libdevice for CUDA Triton and distributions without a CUDA namespace."""

try:
    from triton.language.extra.cuda import libdevice
except ImportError as exc:
    # Cambricon Triton can expose the CUDA namespace without its libdevice symbol.
    if not isinstance(exc, ModuleNotFoundError) and exc.name != "triton.language.extra.cuda":
        raise
    from triton.language.extra import libdevice

__all__ = ["libdevice"]
