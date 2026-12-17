"""
AMD ROCm Device implementation for LightX2V.

AMD ROCm provides CUDA-compatible APIs through HIP (Heterogeneous-computing Interface for Portability).
This module handles AMD-specific optimizations including:
- Disabling cudnn by default, with opt-in MIOpen VAE Conv3D
- sgl_kernel compatibility layer using aiter library (optional; only for the aiter-backed GEMM/RMSNorm path)
- A single fp8-triton GEMM config on RDNA4 (gfx1200/gfx1201)
"""

import os
import sys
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


class AiterSglKernelCompat:
    """Expose AITER operations through the sgl_kernel interface on ROCm."""

    def __init__(self, aiter_module):
        self._aiter = aiter_module
        self._gemm_a8w8 = aiter_module.gemm_a8w8_CK
        self._pertoken_quant = aiter_module.pertoken_quant
        self._dtypes = aiter_module.dtypes
        self._rms_norm = aiter_module.rms_norm
        logger.info("Using aiter as sgl_kernel backend (AMD ROCm optimized)")

    def rmsnorm(self, input, weight, eps, enable_pdl=False):
        # sgl_kernel callers pass enable_pdl even on ROCm. Only CUDA uses it.
        return self._rms_norm(input, weight, eps)

    def fp8_scaled_mm(self, input_quant, weight, input_scale, weight_scale, dtype, bias=None):
        """FP8 GEMM compatible with sgl_kernel.fp8_scaled_mm"""
        return self._gemm_a8w8(input_quant, weight, input_scale, weight_scale, bias, dtype)

    def int8_scaled_mm(self, input_quant, weight, input_scale, weight_scale, dtype, bias=None):
        """INT8 GEMM compatible with sgl_kernel.int8_scaled_mm"""
        return self._gemm_a8w8(input_quant, weight, input_scale, weight_scale, bias, dtype)

    def sgl_per_token_quant_fp8(self, x, out, scale):
        """Per-token FP8 quantization compatible with sgl_kernel.sgl_per_token_quant_fp8"""
        q, s = self._pertoken_quant(x, quant_dtype=self._dtypes.fp8)
        out.copy_(q)
        scale.copy_(s)

    def sgl_per_token_group_quant_fp8(self, x, out, scale, group_size=128, eps=1e-10, fp8_min=-448.0, fp8_max=448.0):
        """Per-token per-group FP8 quantization compatible with sgl_kernel.sgl_per_token_group_quant_fp8"""
        m, k = x.shape
        x_view = x.view(m, -1, group_size)
        x_amax = x_view.abs().float().amax(dim=2).view(m, -1).clamp(eps)
        q = (x_view * (fp8_max / x_amax.unsqueeze(2))).to(torch.float8_e4m3fn).view(m, k)
        s = (x_amax / fp8_max).view(m, -1)
        out.copy_(q)
        scale.copy_(s)


def _get_aiter_sgl_kernel():
    try:
        import aiter
    except ImportError as exc:
        logger.warning(f"Skipping AITER GEMM/RMSNorm ({exc}). To install AITER, run:\n{AITER_INSTALL_CMD}")
        return None
    return AiterSglKernelCompat(aiter)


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
        1. Configure the cuDNN-compatible MIOpen backend for VAE convolution
        2. Inject aiter as sgl_kernel compatibility layer (optional; only the
           aiter-backed GEMM/RMSNorm path needs it)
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

        # Inject aiter as sgl_kernel compatibility layer when available. Optional:
        # torch-native paths (torch._scaled_mm / torch._int_mm fp8/int8 GEMM,
        # torch_sdpa / SageAttention) run without aiter.
        sgl_kernel = _get_aiter_sgl_kernel()
        if sgl_kernel is not None:
            sys.modules["sgl_kernel"] = sgl_kernel
            # Update any module that already imported sgl_kernel. torch.ops and
            # torch.classes are ModuleType subclasses living in sys.modules whose
            # attributes are operator namespaces rather than imported modules, so
            # overwriting them would replace torch.ops.sgl_kernel itself.
            for mod_name, mod in list(sys.modules.items()):
                if mod_name in ("torch.ops", "torch.classes"):
                    continue
                if mod is not None and hasattr(mod, "sgl_kernel"):
                    setattr(mod, "sgl_kernel", sgl_kernel)
            logger.info("  - aiter sgl_kernel compatibility layer enabled (RMSNorm, GEMM)")

    @staticmethod
    def fp8_gemm_triton_configs(device):
        if not is_rdna4(device):
            return None
        from triton import Config

        # Only one default candidate fits the 64 KiB per workgroup. Skip tuning for each new sequence length.
        return [Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 64}, num_stages=2, num_warps=8)]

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
    "AiterSglKernelCompat",
    "AmdRocmDevice",
]
