# SPDX-License-Identifier: Apache-2.0
"""LightX2V-native MAGI-2-preview Stage 1 MoE DiT model (WeightModule + Pre/Transformer/Post Infer)."""

from __future__ import annotations

import torch
import torch.distributed as dist

from lightx2v.models.networks.magi2.arch_config import Magi2PreviewArchConfig
from lightx2v.models.networks.magi2.base_model import Magi2BaseModel
from lightx2v.models.networks.magi2.checkpoint_io import (
    _PREVIEW_EP_SHARD_SUFFIXES,
    check_magi2_preview_arch,
    is_preview_fp32_key,
    map_preview_key,
    resolve_preview_arch_config,
)
from lightx2v.models.networks.magi2.infer.offload.transformer_infer import Magi2PreviewOffloadTransformerInfer
from lightx2v.models.networks.magi2.infer.post_infer import Magi2PreviewPostInfer
from lightx2v.models.networks.magi2.infer.pre_infer import Magi2PreviewPreInfer
from lightx2v.models.networks.magi2.infer.transformer_infer import Magi2PreviewTransformerInfer
from lightx2v.models.networks.magi2.packing import Magi2SegmentLayout
from lightx2v.models.networks.magi2.weights.post_weights import Magi2PreviewPostWeights
from lightx2v.models.networks.magi2.weights.pre_weights import Magi2PreviewPreWeights
from lightx2v.models.networks.magi2.weights.transformer_weights import Magi2PreviewTransformerWeights


class Magi2PreviewModel(Magi2BaseModel):
    """40-layer multi-head MoE + 4-stream v1 mHC DiT for legacy MAGI-2-preview Stage 1 generation."""

    pre_weight_class = Magi2PreviewPreWeights
    transformer_weight_class = Magi2PreviewTransformerWeights
    post_weight_class = Magi2PreviewPostWeights
    _loader_mode = "preview"
    _model_label = "preview"

    def __init__(
        self,
        model_path: str,
        config: dict,
        device: torch.device,
        *,
        arch_config: Magi2PreviewArchConfig | None = None,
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

    def _resolve_arch_config(self, model_path: str, config: dict) -> Magi2PreviewArchConfig:
        return resolve_preview_arch_config(model_path, config)

    def _check_arch_config(self, arch_config: Magi2PreviewArchConfig, model_path: str) -> None:
        check_magi2_preview_arch(arch_config, model_path)

    def _residency_plan_spec(self):
        return map_preview_key, is_preview_fp32_key, _PREVIEW_EP_SHARD_SUFFIXES

    def _init_infer_class(self) -> None:
        self.pre_infer_class = Magi2PreviewPreInfer
        self.post_infer_class = Magi2PreviewPostInfer
        self.transformer_infer_class = Magi2PreviewOffloadTransformerInfer if self.cpu_offload else Magi2PreviewTransformerInfer

    def _init_infer(self) -> None:
        self.pre_infer = self.pre_infer_class(self.config, self.arch_config, sp_group=self.sp_group, param_dtype=self.param_dtype)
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
        video_latents: torch.Tensor,
        audio_latents: torch.Tensor | None,
        text_embeds: torch.Tensor,
        layout: Magi2SegmentLayout,
        coords: torch.Tensor,
        timestep: torch.Tensor,
        ref_patches: torch.Tensor | None = None,
        ref_special: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        def run_once() -> tuple[torch.Tensor, torch.Tensor | None]:
            pre_out = self.pre_infer.infer_preview(
                self.pre_weight,
                video_latents=video_latents,
                audio_latents=audio_latents,
                text_embeds=text_embeds,
                layout=layout,
                coords=coords,
                timestep=timestep,
                ref_patches=ref_patches,
                ref_special=ref_special,
            )
            streams = self.transformer_infer.infer(self.transformer_weights, pre_out)
            return self.post_infer.infer_preview(
                self.post_weight,
                streams,
                layout=layout,
                plan=pre_out.plan,
                include_audio=audio_latents is not None and bool(layout.audio_index.numel()),
            )

        return self._run_with_residency(run_once)
