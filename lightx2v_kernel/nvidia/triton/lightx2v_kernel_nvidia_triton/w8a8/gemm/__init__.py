"""Shared GEMM implementation. Dispatch loads architecture-specific kernels on demand."""

from .generic import w8a8

__all__ = ["w8a8"]
