"""Lazy access to the optional LightX2V NVIDIA CUDA extension."""

import sys
from collections.abc import Callable
from functools import cache
from importlib import import_module
from importlib.util import find_spec
from types import ModuleType

import torch

# Prefer the current wheel, then the two names shipped in older images.
_PACKAGES = ("lightx2v_kernel_nvidia_cuda", "lightx2v_kernel_nvidia", "lightx2v_kernel")


@cache
def _package_name() -> str:
    # All wheels register the same torch.ops.lightx2v_kernel namespace.
    for name in _PACKAGES:
        if sys.modules.get(f"{name}.common_ops") is not None:
            return name

    for name in _PACKAGES:
        if name == "lightx2v_kernel":
            # The in-tree package also exists without a CUDA wheel. Only the
            # legacy extension supplies common_ops and registers the operators.
            if find_spec("lightx2v_kernel.common_ops") is not None:
                import_module("lightx2v_kernel.common_ops")
                return name
            continue
        spec = find_spec(name)
        if spec is not None and spec.origin is not None:
            return name
    raise ImportError("No LightX2V CUDA extension found. Install lightx2v-kernel-nvidia-cuda or use an image with a compatible CUDA wheel.")


def _component(name: str) -> ModuleType:
    # Never try a second binary if the selected wheel fails to initialize.
    module = f"{_package_name()}.{name}"
    try:
        return import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name != module:
            raise
        raise ImportError(f"Missing {module}. Install lightx2v-kernel-nvidia-cuda with {name} support.") from exc


@cache
def cuda_gemm() -> ModuleType:
    return _component("gemm")


@cache
def sm120_gemm_op(name: str) -> Callable:
    """Check the requested Python wrapper and its matching CUDA registration."""
    gemm = cuda_gemm()
    op = getattr(gemm, name, None)
    if not callable(op) or not hasattr(torch.ops.lightx2v_kernel, f"{name}_sm120"):
        raise ImportError(f"{gemm.__name__} lacks {name} for SM120. Install a lightx2v-kernel-nvidia-cuda wheel with this operator.")
    return op


@cache
def cuda_fp8_conv3d() -> Callable:
    # The package loads common_ops. The conv3d module registers fake kernels
    # for both schemas at import time, even when the binary targets SM90.
    package = _package_name()
    import_module(package)
    for op in ("fp8_conv3d_f16_accum_sm120", "fp8_conv3d_f32_accum_sm120"):
        if not hasattr(torch.ops.lightx2v_kernel, op):
            raise ImportError(f"{package} lacks {op}. FP8 Conv3D requires an SM120 build with Conv3D support.")
    module = _component("conv3d")
    fn = getattr(module, "fp8_conv3d", None)
    if not callable(fn):
        raise ImportError(f"{module.__name__} lacks fp8_conv3d. Install lightx2v-kernel-nvidia-cuda with Conv3D support.")
    return fn
