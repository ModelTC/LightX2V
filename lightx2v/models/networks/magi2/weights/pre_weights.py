# SPDX-License-Identifier: Apache-2.0
"""LightX2V WeightModule pre-adapter weights for official MAGI-2 and MAGI-2-preview/Refiner."""

from __future__ import annotations

from lightx2v.common.modules.weight_module import WeightModule
from lightx2v.models.networks.magi2.weights.common import make_mm_weight, make_tensor_weight


class Magi2PreWeights(WeightModule):
    """Official MAGI-2 FP32 modality embedders (pre_adapter.*)."""

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.add_module(
            "video_embedder",
            make_mm_weight(config, "pre_adapter.video_embedder.weight", "pre_adapter.video_embedder.bias", force_fp32=True),
        )
        self.add_module(
            "audio_embedder",
            make_mm_weight(config, "pre_adapter.audio_embedder.weight", "pre_adapter.audio_embedder.bias", force_fp32=True),
        )
        self.add_module(
            "text_embedder",
            make_mm_weight(config, "pre_adapter.text_embedder.weight", "pre_adapter.text_embedder.bias", force_fp32=True),
        )


class Magi2PreviewPreWeights(Magi2PreWeights):
    """Legacy MAGI-2-preview & Refiner pre-adapter weights (adds persistent pre_adapter.rope.bands)."""

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.register_parameter("rope_bands", make_tensor_weight("pre_adapter.rope.bands"))
