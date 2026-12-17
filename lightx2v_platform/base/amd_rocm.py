"""
AMD ROCm Device implementation for LightX2V.

AMD ROCm provides CUDA-compatible APIs through HIP (Heterogeneous-computing Interface for Portability).
This module handles AMD-specific optimizations including:
- Disabling cudnn by default, with opt-in MIOpen VAE Conv3D
"""

import os
from functools import cache

import torch
import torch.distributed as dist
from loguru import logger

from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER

# Detect AMD ROCm platform
IS_AMD_ROCM = hasattr(torch.version, "hip") and torch.version.hip is not None

AITER_REPO = "https://github.com/ROCm/aiter.git"
AITER_COMMIT = "v0.1.21"
AITER_INSTALL_CMD = f"""
# Run in a ROCm PyTorch environment with Triton installed.
git clone --recursive --branch {AITER_COMMIT} {AITER_REPO} /tmp/aiter &&
cd /tmp/aiter &&
AITER_USE_SYSTEM_TRITON=1 pip install --no-build-isolation -e .
""".strip()

VAE_CONV3D_BACKEND_ENV = "LIGHTX2V_VAE_CONV3D_BACKEND"


def _use_miopen_vae_conv3d():
    return os.environ.get(VAE_CONV3D_BACKEND_ENV, "").strip().lower() == "miopen"


@cache
def is_rdna4(device):
    return torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] in ("gfx1200", "gfx1201")


@PLATFORM_DEVICE_REGISTER("amd_rocm")
class AmdRocmDevice:
    """
    AMD ROCm Device implementation for LightX2V.

    AMD ROCm uses CUDA-compatible APIs through HIP.
    This class provides AMD-specific optimizations.
    """

    name = "amd_rocm"

    @staticmethod
    def init_device_env():
        """
        Initialize AMD ROCm optimizations.

        This is called from lightx2v_platform.set_ai_device when platform is amd_rocm.
        """
        logger.info("AMD ROCm platform detected, initializing optimizations...")

        if _use_miopen_vae_conv3d():
            # PyTorch exposes MIOpen through its cuDNN-compatible backend on ROCm.
            # Use the underlying setter to override LightX2V's process-wide default.
            torch._C._set_cudnn_enabled(True)
            logger.info("  - MIOpen enabled for VAE Conv3D")
            if not os.environ.get("MIOPEN_USER_DB_PATH"):
                logger.warning("MIOPEN_USER_DB_PATH is unset; MIOpen tuning results will use its default user database location")
        else:
            # Disable cudnn for faster VAE conv computation
            torch.backends.cudnn.enabled = False
            logger.info("  - cudnn disabled for faster VAE convolution")

    @staticmethod
    def is_available() -> bool:
        """Check if AMD ROCm is available."""
        return IS_AMD_ROCM and torch.cuda.is_available()

    @staticmethod
    def get_device() -> str:
        """Get the device type string. Returns 'cuda' for ROCm compatibility."""
        return "cuda"

    @staticmethod
    def init_parallel_env():
        """Initialize distributed parallel environment for AMD ROCm."""
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(dist.get_rank())


# Export constants
__all__ = [
    "IS_AMD_ROCM",
    "is_rdna4",
    "AITER_REPO",
    "AITER_COMMIT",
    "AITER_INSTALL_CMD",
    "VAE_CONV3D_BACKEND_ENV",
    "AmdRocmDevice",
]
