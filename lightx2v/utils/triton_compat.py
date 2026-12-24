"""Triton math imports shared by optional kernels."""

try:
    from triton.language.extra.cuda import libdevice
except ImportError:
    # MLU Triton exposes libdevice directly under extra.
    from triton.language.extra import libdevice

__all__ = ["libdevice"]
