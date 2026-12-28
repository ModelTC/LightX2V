# SPDX-License-Identifier: Apache-2.0
"""Host memory policy for Qwen layer streaming on MUSA."""

from loguru import logger


def pin_weight(encoder, weight):
    try:
        return weight.pin_memory()
    except RuntimeError:
        logger.warning("[magi2] Qwen pin_memory failed; keeping remaining encoder layers pageable")
        encoder.pin_cpu_weights = False
        return weight
