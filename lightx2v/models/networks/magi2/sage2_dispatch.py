# SPDX-License-Identifier: Apache-2.0
"""Request-scoped MAGI-2 SP dispatch for the optional NVIDIA Triton Sage2 backend."""

from functools import lru_cache

import torch
import torch.distributed as dist
from loguru import logger

from lightx2v.utils.parallel import is_main_process

# Q/K/V layout and sink availability are fixed across MAGI-2 layers.
_sessions = {}


def clear_sessions():
    _sessions.clear()


def _local_backend(q, k, v, sinks):
    try:
        from lightx2v_kernel.nvidia.triton import sage_attn2
    except ImportError:
        # Older kernel wheels do not include the optional SM90 implementation.
        return None
    return sage_attn2 if sage_attn2.is_supported(q, k, v, sinks) else None


@lru_cache(maxsize=4)
def _warn_fallback(reason):
    if is_main_process():
        logger.warning("[magi2] sage_attn2_triton unavailable ({}). Using sage_attn2 with sage2_load_balance=False.", reason)


def get_backend(q, k, v, sinks, used, group, load_balance):
    """Return the agreed kernel and optional scheduler, or the original Sage2 path."""
    if not 0 < used <= 1_048_576:
        _warn_fallback("sequence length outside 1–1048576 tokens")
        return None, None
    if not q.is_cuda or group is None or not dist.is_initialized() or dist.get_world_size(group) != 8 or dist.get_backend(group) != "nccl":
        _warn_fallback("requires CUDA with an 8-rank NCCL sequence-parallel group")
        return None, None
    if torch.cuda.is_current_stream_capturing():
        _warn_fallback("CUDA graph capture")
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
        if not selected:
            _warn_fallback("unsupported GPU, kernel or tensor layout on at least one rank")
        elif dist.get_rank(group) == 0:
            logger.info("[magi2] {} tokens, attention=sage_attn2_triton, sage2_load_balance={}", used, selected == 2)
        kernel = backend.sage_attn2_triton if selected else None
        balancer = backend.WaveBalance(group, q.device, used) if selected == 2 else None
        _sessions[key] = kernel, balancer
    return _sessions[key]
