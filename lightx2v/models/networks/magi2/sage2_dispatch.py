# SPDX-License-Identifier: Apache-2.0
"""Request-scoped MAGI-2 SP dispatch for the optional NVIDIA Triton Sage2 backend."""

import torch
import torch.distributed as dist
from loguru import logger

# Q/K/V layout and sink availability are fixed across MAGI-2 layers.
_sessions = {}


def clear_sessions():
    _sessions.clear()


def _local_backend(q, k, v, sinks):
    try:
        from lightx2v_kernel_nvidia_triton import sage_attn2
    except ImportError:
        # Older kernel wheels do not include the optional SM90 implementation.
        return None
    return sage_attn2 if sage_attn2.is_supported(q, k, v, sinks) else None


def get_backend(q, k, v, sinks, used, group, load_balance):
    """Return the agreed kernel and optional scheduler, or the original Sage2 path."""
    if not (300_000 <= used <= 1_048_576) or group is None or q.device.type != "cuda":
        return None, None
    if not dist.is_initialized() or dist.get_world_size(group) != 8 or dist.get_backend(group) != "nccl" or torch.cuda.is_current_stream_capturing():
        return None, None
    key = (group, q.device, used, load_balance)
    if key not in _sessions:
        backend = _local_backend(q, k, v, sinks)
        # A rank without the kernels or SM90 must also participate. Never start
        # optional P2P if even one peer needs the original SageAttention path.
        local = 0 if backend is None else 1 + int(load_balance)
        mode = torch.tensor([local], dtype=torch.int32, device=q.device)
        dist.all_reduce(mode, op=dist.ReduceOp.MIN, group=group)
        selected = mode.item()
        if dist.get_rank(group) == 0:
            logger.info("[magi2] {} tokens, attention={}, sage2_load_balance={}", used, "sage_attn2_triton" if selected else "sage_attn2", selected == 2)
        kernel = backend.sage_attn2_triton if selected else None
        balancer = backend.WaveBalance(group, q.device, used) if selected == 2 else None
        _sessions[key] = kernel, balancer
    return _sessions[key]
