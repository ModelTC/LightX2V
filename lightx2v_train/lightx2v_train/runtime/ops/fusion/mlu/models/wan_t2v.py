"""MLU interleaved rotary embeddings for native Wan training."""

from functools import partial
from os import environ
from typing import NamedTuple

import torch
from loguru import logger

from ..flash_attention import bang_flash_attention
from ..rotary import mlu_interleaved_rope

_rotary_usage_logged = False


class WanRotaryTable(NamedTuple):
    frequencies: torch.Tensor
    sin: torch.Tensor
    cos: torch.Tensor


def build_rotary_table(frequencies, grid):
    """Flatten one 3D grid in the patch embedding's token order."""
    frames, height, width = grid
    channels = frequencies.size(1)
    spatial_channels = channels // 3
    time, vertical, horizontal = frequencies.split([channels - 2 * spatial_channels, spatial_channels, spatial_channels], dim=1)
    table = torch.cat(
        (
            time[:frames, None, None].expand(frames, height, width, -1, -1),
            vertical[None, :height, None].expand(frames, height, width, -1, -1),
            horizontal[None, None, :width].expand(frames, height, width, -1, -1),
        ),
        dim=-2,
    ).flatten(0, 2)
    cos = table[..., 0].repeat_interleave(2, dim=-1)
    sin = table[..., 1].repeat_interleave(2, dim=-1)
    return WanRotaryTable(frequencies, sin, cos)


def prepare_rotary(frequencies, grid_sizes):
    if frequencies.device.type != "mlu" or frequencies.ndim != 3 or frequencies.size(-1) != 2 or frequencies.dtype != torch.float32 or frequencies.requires_grad:
        return frequencies
    grids = grid_sizes.tolist()
    if not grids or any(grid != grids[0] for grid in grids) or min(grids[0]) < 1 or max(grids[0]) > frequencies.size(0):
        return frequencies
    return build_rotary_table(frequencies, grids[0])


def apply_rotary_qk(query, key, grid_sizes, frequencies, *, eager):
    global _rotary_usage_logged

    if not isinstance(frequencies, WanRotaryTable):
        return eager(query, grid_sizes, frequencies), eager(key, grid_sizes, frequencies)
    seq_len, head_dim = frequencies.cos.shape
    if (
        query.ndim != 4
        or query.shape != key.shape
        or query.device.type != "mlu"
        or query.device != key.device
        or query.device != frequencies.cos.device
        or query.dtype != torch.bfloat16
        or key.dtype != query.dtype
        or not 1 <= query.size(0) <= 10240
        or seq_len > query.size(1)
        or not 2 <= head_dim <= 256
        or query.size(-1) != head_dim
    ):
        return eager(query, grid_sizes, frequencies.frequencies), eager(key, grid_sizes, frequencies.frequencies)

    q_rotated, k_rotated = mlu_interleaved_rope(query[:, :seq_len], key[:, :seq_len], frequencies.sin, frequencies.cos)
    if not _rotary_usage_logged:
        logger.info(
            "[train] Wan MLU rotary_qk active rank={} batch={} tokens={} heads={} head_dim={}",
            environ.get("RANK", "0"),
            query.size(0),
            seq_len,
            query.size(2),
            head_dim,
        )
        _rotary_usage_logged = True
    if seq_len == query.size(1):
        return q_rotated, k_rotated
    return torch.cat((q_rotated, query[:, seq_len:]), dim=1), torch.cat((k_rotated, key[:, seq_len:]), dim=1)


def configure(transformer, features):
    if "flash_attention" in features:
        try:
            import flash_attn_2_bang  # noqa: F401
            from flash_attn import flash_attn_func  # noqa: F401
        except ImportError:
            logger.warning("[train] Wan flash_attention unavailable: Cambricon flash_attn is missing")
        else:
            for block in transformer.blocks:
                self_attn, cross_attn = block.self_attn, block.cross_attn
                self_attn.attention = partial(self_attn.attention, attention_compute=bang_flash_attention)
                cross_attn.attention = partial(cross_attn.attention, attention_compute=bang_flash_attention)
    if "rotary_qk" not in features:
        return
    try:
        from torch_mlu_ops import apply_rotary  # noqa: F401
    except ImportError:
        logger.warning("[train] Wan rotary_qk unavailable: torch_mlu_ops.apply_rotary is missing")
        return
    transformer.rope_prepare = prepare_rotary
    for block in transformer.blocks:
        block.self_attn.rope_apply_qk = apply_rotary_qk
