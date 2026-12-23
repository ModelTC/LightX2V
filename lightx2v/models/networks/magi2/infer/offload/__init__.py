# SPDX-License-Identifier: Apache-2.0
"""LightX2V native EventSlotWeightAsyncStreamManager block offload inference for MAGI-2."""

from lightx2v.models.networks.magi2.infer.offload.transformer_infer import (
    Magi2OffloadTransformerInfer,
    Magi2PreviewOffloadTransformerInfer,
    Magi2RefinerOffloadTransformerInfer,
)

__all__ = [
    "Magi2OffloadTransformerInfer",
    "Magi2PreviewOffloadTransformerInfer",
    "Magi2RefinerOffloadTransformerInfer",
]
