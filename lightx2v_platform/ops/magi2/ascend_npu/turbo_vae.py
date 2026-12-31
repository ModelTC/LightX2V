# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU layout and Triton tiling helpers for MAGI-2 TurboVAE."""

from __future__ import annotations

import torch

# Plain row-major ACL formats: ACL_FORMAT_NCHW (0), ACL_FORMAT_ND (2), ACL_FORMAT_NCDHW (30).
# Magi2TurboUpsample reshapes 4D Conv2d output (NCHW=0) into 5D views without changing storage.
_PLAIN_NPU_FORMATS = (0, 2, 30)
_VECTORCORE_CACHE: dict[int, int] = {}


def is_plain_layout(x: torch.Tensor) -> bool:
    """Return True when an NPU tensor uses plain row-major storage safe for Triton indexing."""
    if x.device.type != "npu":
        return True
    try:
        import torch_npu

        return int(torch_npu.get_npu_format(x)) in _PLAIN_NPU_FORMATS
    except Exception:
        return False


def triton_grid_cap(device: torch.device) -> int:
    """Cap persistent Triton programs to the NPU vector core count."""
    idx = device.index if device.index is not None else 0
    cached = _VECTORCORE_CACHE.get(idx)
    if cached is not None:
        return cached
    cap = 48
    try:
        import triton

        props = triton.runtime.driver.active.utils.get_device_properties(idx)
        cap = max(1, int(props.get("num_vectorcore", 48)))
    except Exception:
        cap = 48
    _VECTORCORE_CACHE[idx] = cap
    return cap


def triton_block_p(channels: int) -> int:
    """Choose spatial tile width that stays within Ascend UB capacity."""
    return max(16, min(128, 8192 // channels))
