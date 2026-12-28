# SPDX-License-Identifier: Apache-2.0
"""LightX2V inference modules (Pre/Transformer/Post/Offload) for MAGI-2 and MAGI-2-preview/Refiner."""

from lightx2v.models.networks.magi2.infer.module_io import (
    Magi2PreInferOut,
    Magi2PreviewPreInferOut,
    Magi2RefinerPreInferOut,
)
from lightx2v.models.networks.magi2.infer.offload.transformer_infer import (
    Magi2OffloadTransformerInfer,
    Magi2PreviewOffloadTransformerInfer,
    Magi2RefinerOffloadTransformerInfer,
)
from lightx2v.models.networks.magi2.infer.post_infer import Magi2PostInfer, Magi2PreviewPostInfer
from lightx2v.models.networks.magi2.infer.pre_infer import Magi2PreInfer, Magi2PreviewPreInfer
from lightx2v.models.networks.magi2.infer.transformer_infer import (
    Magi2PreviewTransformerInfer,
    Magi2RefinerTransformerInfer,
    Magi2TransformerInfer,
)

__all__ = [
    "Magi2OffloadTransformerInfer",
    "Magi2PostInfer",
    "Magi2PreInfer",
    "Magi2PreInferOut",
    "Magi2PreviewOffloadTransformerInfer",
    "Magi2PreviewPostInfer",
    "Magi2PreviewPreInfer",
    "Magi2PreviewPreInferOut",
    "Magi2PreviewTransformerInfer",
    "Magi2RefinerOffloadTransformerInfer",
    "Magi2RefinerPreInferOut",
    "Magi2RefinerTransformerInfer",
    "Magi2TransformerInfer",
]
