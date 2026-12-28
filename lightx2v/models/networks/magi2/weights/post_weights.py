# SPDX-License-Identifier: Apache-2.0
"""LightX2V WeightModule post-adapter weights for official MAGI-2 and MAGI-2-preview/Refiner."""

from __future__ import annotations

from lightx2v.common.modules.weight_module import WeightModule
from lightx2v.models.networks.magi2.weights.common import make_fp32_rms_weight, make_mm_weight


class Magi2PostWeights(WeightModule):
    """Official MAGI-2 FP32 output projections (post_adapter.*, unscaled RMSNorm)."""

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.add_module(
            "final_linear_video",
            make_mm_weight(config, "post_adapter.final_linear_video.weight", None, force_fp32=True),
        )
        self.add_module(
            "final_linear_audio",
            make_mm_weight(config, "post_adapter.final_linear_audio.weight", None, force_fp32=True),
        )


class Magi2PreviewPostWeights(Magi2PostWeights):
    """Legacy MAGI-2-preview & Refiner post-adapter weights (adds weighted video/audio RMSNorms)."""

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.add_module("final_norm_video", make_fp32_rms_weight("post_adapter.final_norm_video.weight"))
        self.add_module("final_norm_audio", make_fp32_rms_weight("post_adapter.final_norm_audio.weight"))
