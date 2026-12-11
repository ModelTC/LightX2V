"""
AMD ROCm optimized attention using aiter library.
Provides significantly faster attention computation on AMD GPUs (2.5x-6x speedup).
Internally uses FA3 (fmha_v3) when conditions are met.
"""

import functools

import torch
from loguru import logger

from lightx2v_platform.ops.attn.template import AttnWeightTemplate
from lightx2v_platform.registry_factory import PLATFORM_ATTN_WEIGHT_REGISTER

# Detect AMD ROCm platform
IS_AMD_ROCM = hasattr(torch.version, "hip") and torch.version.hip is not None

# aiter installation info
AITER_REPO = "https://github.com/ROCm/aiter.git"
AITER_COMMIT = "a7d3bf8cd47afbaf6a6133c1f12e3b01d2c27b0e"
AITER_INSTALL_CMD = f"""
# One-line install command for aiter (AMD ROCm optimized kernels):
git clone {AITER_REPO} /tmp/aiter && \\
cd /tmp/aiter && \\
git checkout {AITER_COMMIT} && \\
pip install -e .
"""

# Try to import aiter (AMD ROCm optimized)
aiter_flash_attn_varlen_func = None
AITER_AVAILABLE = False
AITER_IMPORT_ERROR = None

try:
    from aiter import flash_attn_varlen_func as aiter_flash_attn_varlen_func

    AITER_AVAILABLE = True
    logger.info("aiter flash_attn_varlen_func found (AMD ROCm optimized)")
except ImportError as e:
    AITER_IMPORT_ERROR = str(e)
    if IS_AMD_ROCM:
        logger.warning(f"aiter not found on AMD ROCm platform. For optimal performance, please install aiter:\n{AITER_INSTALL_CMD}")
    else:
        logger.debug("aiter not found (only available on AMD ROCm platform)")

# The gfx11/gfx12 CK FMHA forward runs one head's Q tiles together only for bhsd q (sequence stride == head dim).
# With bshd input the workgroups running at once read the K/V of every head, which misses the caches once that K/V
# outgrows the last-level cache (64 MB on gfx1201).
_HEAD_MAJOR_MIN_KV_BYTES = 64 << 20


@functools.cache
def _ck_runs_bhsd_head_major(device):
    return torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] in ("gfx1200", "gfx1201")


def _to_bhsd(q, k, v):
    """q, plus k and v if device memory allows, copied to bhsd memory and returned as [S, H, D] views."""
    free = torch.cuda.mem_get_info(q.device)[0] + torch.cuda.memory_reserved(q.device) - torch.cuda.memory_allocated(q.device)
    out_bytes = q.shape[0] * q.shape[1] * v.shape[-1] * v.element_size()
    q_bytes = q.numel() * q.element_size()
    kv_bytes = k.numel() * k.element_size() + v.numel() * v.element_size()
    to_bhsd = lambda t: t.transpose(0, 1).contiguous().transpose(0, 1)  # noqa: E731
    if free >= q_bytes + kv_bytes + out_bytes:
        return to_bhsd(q), to_bhsd(k), to_bhsd(v)
    if free >= q_bytes + out_bytes:
        return to_bhsd(q), k, v
    return q, k, v


@PLATFORM_ATTN_WEIGHT_REGISTER("aiter_attn")
class AiterAttnWeight(AttnWeightTemplate):
    """
    AMD ROCm optimized attention using aiter library.

    Performance:
        - 2.5x-6x faster than flash_attn package on AMD GPUs
        - Automatically uses FA3 (fmha_v3) when conditions are met

    Requirements:
        - aiter library (AMD ROCm)
        - AMD GPU with ROCm support
    """

    def __init__(self):
        self.config = {}

        # Check platform first
        if not IS_AMD_ROCM:
            raise RuntimeError(
                "aiter_attn is only available on AMD ROCm platform.\n"
                "Current platform is not AMD ROCm (torch.version.hip is not set).\n"
                "For NVIDIA GPUs, please use 'flash_attn2' or 'flash_attn3' instead."
            )

        # Check aiter availability
        if not AITER_AVAILABLE:
            raise ImportError(f"aiter is not installed on AMD ROCm platform.\nImport error: {AITER_IMPORT_ERROR}\nPlease install aiter for optimal performance:\n{AITER_INSTALL_CMD}")

    def apply(
        self,
        q,
        k,
        v,
        cu_seqlens_q=None,
        cu_seqlens_kv=None,
        max_seqlen_q=None,
        max_seqlen_kv=None,
        **kwargs,
    ):
        if len(q.shape) == 3:
            bs = 1
        elif len(q.shape) == 4:
            bs = q.shape[0]
            q = q.reshape(-1, q.shape[-2], q.shape[-1])
            k = k.reshape(-1, k.shape[-2], k.shape[-1])
            v = v.reshape(-1, v.shape[-2], v.shape[-1])

        # Callers may build cu_seqlens on CPU; the varlen kernel requires them on
        # the compute device, same as the flash_attn2/flash_attn3 paths do.
        if cu_seqlens_q is not None and cu_seqlens_q.is_cpu:
            cu_seqlens_q = cu_seqlens_q.to(q.device, non_blocking=True)
        if cu_seqlens_kv is not None and cu_seqlens_kv.is_cpu:
            cu_seqlens_kv = cu_seqlens_kv.to(k.device, non_blocking=True)

        kv_bytes = k.numel() * k.element_size() + v.numel() * v.element_size()
        if cu_seqlens_q is not None and cu_seqlens_q.numel() == 2 and kv_bytes > _HEAD_MAJOR_MIN_KV_BYTES and _ck_runs_bhsd_head_major(q.device):
            q, k, v = _to_bhsd(q, k, v)

        x = aiter_flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_kv,
            max_seqlen_q,
            max_seqlen_kv,
        ).reshape(bs * max_seqlen_q, -1)
        return x
