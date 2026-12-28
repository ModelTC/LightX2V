# SPDX-License-Identifier: Apache-2.0
"""Resolve libdevice for CUDA Triton and distributions without a CUDA namespace."""

try:
    from triton.language.extra.cuda import libdevice
except ModuleNotFoundError:
    from triton.language.extra import libdevice

__all__ = ["libdevice"]
