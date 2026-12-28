# SPDX-License-Identifier: Apache-2.0
"""LightX2V-native official MAGI-2 single-stage MoE DiT model (WeightModule + Pre/Transformer/Post Infer)."""

from __future__ import annotations

import torch
import torch.distributed as dist

from lightx2v.models.networks.magi2.arch_config import Magi2ArchConfig
from lightx2v.models.networks.magi2.base_model import Magi2BaseModel
from lightx2v.models.networks.magi2.checkpoint_io import (
    check_magi2_official_arch,
    resolve_magi2_arch_config,
)
from lightx2v.models.networks.magi2.infer.offload.transformer_infer import Magi2OffloadTransformerInfer
from lightx2v.models.networks.magi2.infer.post_infer import Magi2PostInfer
from lightx2v.models.networks.magi2.infer.pre_infer import Magi2PreInfer
from lightx2v.models.networks.magi2.infer.transformer_infer import Magi2TransformerInfer
from lightx2v.models.networks.magi2.magi2_packing import Magi2OfficialSequence
from lightx2v.models.networks.magi2.weights.post_weights import Magi2PostWeights
from lightx2v.models.networks.magi2.weights.pre_weights import Magi2PreWeights
from lightx2v.models.networks.magi2.weights.transformer_weights import Magi2TransformerWeights


class Magi2Model(Magi2BaseModel):
    """40-layer GQA + Multi-Head MoE + 4-stream v2 mHC DiT for official MAGI-2."""

    pre_weight_class = Magi2PreWeights
    transformer_weight_class = Magi2TransformerWeights
    post_weight_class = Magi2PostWeights
    _loader_mode = "official"
    _model_label = "magi2"

    def __init__(
        self,
        model_path: str,
        config: dict,
        device: torch.device,
        *,
        arch_config: Magi2ArchConfig | None = None,
        param_dtype: torch.dtype = torch.bfloat16,
        sp_group: dist.ProcessGroup | None = None,
        ep_group: dist.ProcessGroup | None = None,
        initially_on_cpu: bool | None = None,
        lora_path: str | None = None,
        lora_strength: float = 1.0,
        weight_dict: dict[str, torch.Tensor] | None = None,
    ) -> None:
        super().__init__(
            model_path,
            config,
            device,
            arch_config=arch_config,
            param_dtype=param_dtype,
            sp_group=sp_group,
            ep_group=ep_group,
            initially_on_cpu=initially_on_cpu,
            lora_path=lora_path,
            lora_strength=lora_strength,
            weight_dict=weight_dict,
        )

    def _resolve_arch_config(self, model_path: str, config: dict) -> Magi2ArchConfig:
        return resolve_magi2_arch_config(model_path, config)

    def _check_arch_config(self, arch_config: Magi2ArchConfig, model_path: str) -> None:
        check_magi2_official_arch(arch_config, model_path)

    def _init_infer_class(self) -> None:
        self.pre_infer_class = Magi2PreInfer
        self.post_infer_class = Magi2PostInfer
        if self.dense_weight_sharding:
            from lightx2v.models.networks.magi2.infer.dense_sharding import ShardedMagi2OffloadTransformerInfer, ShardedMagi2TransformerInfer

            self.transformer_infer_class = ShardedMagi2OffloadTransformerInfer if self.cpu_offload else ShardedMagi2TransformerInfer
        else:
            self.transformer_infer_class = Magi2OffloadTransformerInfer if self.cpu_offload else Magi2TransformerInfer

    def _init_infer(self) -> None:
        self.pre_infer = self.pre_infer_class(self.config, self.arch_config, param_dtype=self.param_dtype)
        self.post_infer = self.post_infer_class(self.config, self.arch_config, sp_group=self.sp_group)
        self.transformer_infer = self.transformer_infer_class(
            self.config,
            self.arch_config,
            sp_group=self.sp_group,
            ep_group=self.ep_group,
        )
        self._init_offload_manager()

    @torch.no_grad()
    def infer(
        self,
        *,
        seq: Magi2OfficialSequence,
        video_tokens: torch.Tensor,
        video_t_per_frame: torch.Tensor,
        audio_tokens: torch.Tensor | None,
        audio_t: float,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Predict (video_velocity [V, 48] fp32, audio_velocity [A, 64] fp32) for one Euler step."""

        def run_once() -> tuple[torch.Tensor, torch.Tensor | None]:
            pre_out = self.pre_infer.infer(
                self.pre_weight,
                seq=seq,
                video_tokens=video_tokens,
                video_t_per_frame=video_t_per_frame,
                audio_tokens=audio_tokens,
                audio_t=audio_t,
            )
            streams = self.transformer_infer.infer(self.transformer_weights, pre_out)
            return self.post_infer.infer(self.post_weight, streams, seq=seq)

        return self._run_with_residency(run_once)
