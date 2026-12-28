# SPDX-License-Identifier: Apache-2.0
"""Loading helpers for the MAGI-2 per-channel E4M3 VAE checkpoints."""

from __future__ import annotations

import torch
from loguru import logger


def restore_vae_weights(state: dict[str, torch.Tensor], *, keep_fp8_linears: bool = False) -> None:
    """Restore convolution weights once, before the VAE's native dtype and offload handling."""
    restored = 0
    for key in list(state):
        weight = state.get(key)
        if not isinstance(weight, torch.Tensor) or weight.dtype != torch.float8_e4m3fn:
            continue
        scale = state.get(key + "_scale")
        if weight.ndim < 2 or scale is None or scale.dtype != torch.float32 or scale.ndim != weight.ndim or scale.shape[2:] != (1,) * (weight.ndim - 2):
            raise ValueError(f"Invalid or missing FP8 scale for {key}")
        if scale.shape[:2] not in ((weight.size(0), 1), (1, weight.size(1))):
            raise ValueError(f"Invalid FP8 scale shape for {key}")
        if keep_fp8_linears and weight.ndim == 2:
            continue
        state[key] = weight.float().mul_(scale)
        del state[key + "_scale"]
        restored += 1
    if restored:
        logger.info(f"[magi2] dequantized {restored} FP8 VAE weights at load time")
