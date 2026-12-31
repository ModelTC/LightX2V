"""Device-aware launch configuration heuristics for Triton attention kernels.

The historical defaults in this repository were tuned for NVIDIA
Ampere/Hopper: 32-lane warps, a large register file, and 3-5 stage software
pipelines.  Intel Xe2 GPUs (e.g. Arc Pro B70 / Battlemage) have 16-lane warps
and a smaller register file, so deep pipelines spill registers.  Instead of
copying CUDA constants into every kernel, select ``(num_warps, num_stages)``
from the device type and the kernel problem shape while keeping the CUDA
choices identical to the previous hard-coded values.

Only a small, measured table is encoded here.  Tile sizes stay owned by the
kernel callers because for sparse attention they also define the routing
block grid.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

try:  # Triton is an optional dependency; keep CPU-only imports working.
    import triton.language as _tl
except ImportError:  # pragma: no cover - exercised only without Triton
    _tl = None

# Whether the installed Triton exposes the stable tensor-descriptor API
# (``tl.make_tensor_descriptor`` and friends), which lowers to 2D block IO on
# Xe2.
HAS_TENSOR_DESCRIPTOR_API = _tl is not None and hasattr(_tl, "make_tensor_descriptor")


class LaunchConfig(NamedTuple):
    num_warps: int
    num_stages: int


def _device_type(device) -> str:
    if isinstance(device, str):
        return torch.device(device).type
    device_type = getattr(device, "type", None)
    if device_type is not None:
        return device_type
    return torch.device(device).type


def triton_attn_launch_config(
    device,
    *,
    head_dim: int,
    block_m: int,
    block_n: int,
    cuda_num_warps: int,
    cuda_num_stages: int,
) -> LaunchConfig:
    """Return ``(num_warps, num_stages)`` for a Triton attention kernel.

    Devices other than ``xpu`` (including CUDA) get the caller-supplied
    defaults back unchanged so existing tuning is preserved bit-for-bit.
    On XPU the choices come from measurements on Arc Pro B70 (Xe2), bf16:

    * Sparse SLA forward, 64x64 tiles, head_dim=128, sequence 8k-37k at 15%
      selected KV blocks: 8 warps / 2 stages -> 16 warps / 2 stages improves
      37k-token attention from ~182 ms to ~160 ms (tensor-descriptor kernel).
    * Deeper pipelines (3-5 stages) were slower or spilled on every measured
      shape, so XPU always uses at most 2 stages.
    """
    if _device_type(device) != "xpu":
        return LaunchConfig(cuda_num_warps, cuda_num_stages)

    # Xe2: shallow pipelines, more warps for larger tiles / head dims.
    if head_dim >= 128 and block_m * block_n >= 64 * 64:
        return LaunchConfig(16, 2)
    return LaunchConfig(8, 2)


def supports_tensor_descriptor(tensor: torch.Tensor) -> bool:
    """Whether ``tensor`` can back a Triton tensor-descriptor load/store.

    Requirements: an XPU tensor, Triton with the stable descriptor API, a
    contiguous layout, and a 16-byte aligned innermost extent (the Xe2 2D
    block-IO alignment requirement for bf16/fp16 activations).
    """
    if not HAS_TENSOR_DESCRIPTOR_API or not isinstance(tensor, torch.Tensor):
        return False
    if tensor.device.type != "xpu" or not tensor.is_contiguous():
        return False
    inner = tensor.shape[-1]
    return inner > 0 and (inner * tensor.element_size()) % 16 == 0
