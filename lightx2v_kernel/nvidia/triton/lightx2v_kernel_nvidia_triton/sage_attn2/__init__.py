# SPDX-License-Identifier: Apache-2.0
"""Hopper SageAttention 2 with fused sinks, for BF16 8:1 grouped-query attention."""

import torch
import triton

from ..hardware import get_device_info
from .balance import WaveBalance

__all__ = ["WaveBalance", "is_supported", "sage_attn2_triton"]


def is_supported(q, k, v, sinks):
    """Probe locally before the caller agrees on a backend across all SP ranks."""
    if not q.is_cuda or get_device_info(q.device) != (90, 132) or not triton.__version__.startswith("3.6."):
        return False
    if not (
        q.shape[1:] == (8, 128)
        and k.shape == (q.size(0), 1, 128)
        and v.shape == k.shape
        and all(t.device == q.device and t.dtype == torch.bfloat16 and t.is_contiguous() for t in (q, k, v))
        and sinks is not None
        and sinks.device == q.device
        and sinks.numel() == 8
    ):
        return False
    # Keep the experimental Hopper APIs optional for the other Triton kernels.
    try:
        from .sm90 import launch_slice, prepare  # noqa: F401
    except (ImportError, AttributeError, RuntimeError):
        return False
    return True


def sage_attn2_triton(q, k, v, sinks, used, softmax_scale, balancer: WaveBalance | None = None):
    """Run after is_supported and group agreement. Exclude padding from all reductions."""
    from .sm90 import launch_slice, prepare

    out = torch.empty_like(q)
    state = prepare(q[None, :used], k[None, :used], v[None, :used], softmax_scale, sinks.reshape(-1))
    if balancer is None:
        launch_slice(state, out[None, :used], 0, used)
    else:
        balancer.run(state, out[None, :used], launch_slice)
    out[used:].zero_()
    return out
