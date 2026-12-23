# SPDX-License-Identifier: Apache-2.0
"""LightX2V WeightModule containers for official MAGI-2 and MAGI-2-preview/Refiner."""

from lightx2v.models.networks.magi2.weights.post_weights import Magi2PostWeights, Magi2PreviewPostWeights
from lightx2v.models.networks.magi2.weights.pre_weights import Magi2PreWeights, Magi2PreviewPreWeights
from lightx2v.models.networks.magi2.weights.transformer_weights import (
    Magi2BlockWeights,
    Magi2PreviewBlockWeights,
    Magi2PreviewTransformerWeights,
    Magi2RefinerBlockWeights,
    Magi2RefinerTransformerWeights,
    Magi2TransformerWeights,
)

__all__ = [
    "Magi2BlockWeights",
    "Magi2PostWeights",
    "Magi2PreWeights",
    "Magi2PreviewBlockWeights",
    "Magi2PreviewPostWeights",
    "Magi2PreviewPreWeights",
    "Magi2PreviewTransformerWeights",
    "Magi2RefinerBlockWeights",
    "Magi2RefinerTransformerWeights",
    "Magi2TransformerWeights",
]
