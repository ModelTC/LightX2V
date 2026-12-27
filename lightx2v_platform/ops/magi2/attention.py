"""FlashAttention 2 is independent of the Preview Triton kernels."""

import torch
from loguru import logger

from lightx2v_platform.base.global_var import AI_DEVICE, PLATFORM
from lightx2v_platform.ops.magi2 import get_op

_flash = None
if PLATFORM == "cuda":
    try:
        from flash_attn import flash_attn_func as _flash
    except ImportError as error:
        logger.warning(f"MAGI-2 will use slow PyTorch attention because FlashAttention 2 is unavailable: {error}")


def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, with_lse=False):
    """Sequence-major attention for one clip. Return None for the portable implementation."""
    op = get_op(q, "flash_attention")
    if op is not None:
        return op(q, k, v, with_lse=with_lse)
    if _flash is None or q.device.type != AI_DEVICE:
        return None
    if with_lse:
        out, lse, _ = _flash(q[None], k[None], v[None], softmax_scale=q.size(-1) ** -0.5, return_attn_probs=True)
        return out[0], lse[0].T
    return _flash(q[None], k[None], v[None])[0]
