# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 Refiner dense GQA + block-window DiT wrapper with SP, compile, and offload."""

from __future__ import annotations

import math

import torch
import torch.distributed as dist
from torch import nn

from lightx2v.models.networks.magi2.arch_config import Magi2RefinerArchConfig
from lightx2v.models.networks.magi2.base_model import Magi2DiTBase
from lightx2v.models.networks.magi2.layers import Magi2PostAdapter, Magi2PreAdapter, Magi2RefinerBlock
from lightx2v.models.networks.magi2.loader import Magi2ExpertShard, check_magi2_arch, load_dit_weights_from_dir
from lightx2v.models.networks.magi2.packing import (
    SEQ_BUCKET,
    Magi2BlockGrid,
    Magi2SegmentLayout,
    cached_block_scan_order,
    cached_ffa_ranges,
    gather_packed_rows,
    local_row_range,
)


class Magi2RefinerModel(Magi2DiTBase):
    """30-layer dense GQA + 3D block-window DiT for MAGI-2 Stage 2 1080p refinement."""

    def __init__(
        self,
        *,
        checkpoint_dir: str,
        config: dict,
        arch_config: Magi2RefinerArchConfig | None = None,
        device: torch.device,
        param_dtype: torch.dtype = torch.bfloat16,
        sp_group: dist.ProcessGroup | None = None,
        initially_on_cpu: bool | None = None,
    ) -> None:
        super().__init__()
        self.arch_config = arch_config or Magi2RefinerArchConfig()
        self.param_dtype = param_dtype

        check_magi2_arch(self.arch_config, checkpoint_dir)

        with torch.device("meta"):
            self.pre_adapter = Magi2PreAdapter(self.arch_config)
            self.blocks = nn.ModuleList(
                [
                    Magi2RefinerBlock(
                        self.arch_config,
                        layer_idx=layer_idx,
                        sp_group=sp_group,
                    )
                    for layer_idx in range(self.arch_config.num_layers)
                ]
            )
            self.post_adapter = Magi2PostAdapter(self.arch_config)

        cpu_offload = bool(config.get("cpu_offload", False))
        stage_offload = bool(config.get("stage_offload", False))
        if initially_on_cpu is None:
            # With stage_offload, Refiner rests on pinned CPU until Stage 2 begins.
            initially_on_cpu = cpu_offload or stage_offload
        load_device = torch.device("cpu") if initially_on_cpu else device

        load_dit_weights_from_dir(
            self,
            checkpoint_dir=checkpoint_dir,
            is_preview=False,
            shard=Magi2ExpertShard.from_group(ep_group=None, num_heads=1, num_experts=1),
            param_dtype=param_dtype,
            device=load_device,
            pin_cpu=cpu_offload and initially_on_cpu,
            max_workers=int(config.get("magi2_load_workers", 4)),
        )
        self.init_residency(
            config=config,
            arch_config=self.arch_config,
            device=device,
            sp_group=sp_group,
            initially_on_cpu=initially_on_cpu,
        )
        self._log_param_summary("refiner", self)

    def infer_block(
        self,
        block: nn.Module,
        x: torch.Tensor,
        rope: torch.Tensor,
        modality_ids: torch.Tensor,
        q_ranges: torch.Tensor,
        k_ranges: torch.Tensor,
    ) -> torch.Tensor:
        return block(
            x,
            rope=rope,
            modality_ids=modality_ids,
            q_ranges=q_ranges,
            k_ranges=k_ranges,
        )

    @torch.no_grad()
    def forward(
        self,
        *,
        video_latents: torch.Tensor,
        audio_latents: torch.Tensor | None = None,
        text_embeds: torch.Tensor,
        layout: Magi2SegmentLayout,
        coords: torch.Tensor,
        timestep: torch.Tensor | None,
        ref_patches: torch.Tensor | None = None,
        ref_special: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        del ref_special, timestep
        if audio_latents is not None or ref_patches is not None:
            raise ValueError("Magi2RefinerModel does not accept audio_latents or ref_patches")

        def run_once() -> tuple[torch.Tensor, torch.Tensor | None]:
            arch = self.arch_config
            num_tail = int(layout.text_index.numel())
            num_video = layout.video_index.numel()
            total = num_video + num_tail
            padded_total = math.ceil(total / SEQ_BUCKET) * SEQ_BUCKET
            num_bucket_pad = padded_total - total

            grid0 = Magi2BlockGrid.from_arch_config(arch_config=arch, latent_thw=layout.video_latent_thw, num_tail_tokens=num_tail)
            order, inverse = cached_block_scan_order(grid=grid0, device=video_latents.device)
            plan, row_range = local_row_range(padded_total, self.sp_group)
            lo = row_range[0] if row_range is not None else 0
            orig_indices = order[lo : lo + plan.local_len]
            if orig_indices.numel() < plan.local_len:
                orig_indices = torch.cat((orig_indices, order[-1:].expand(plan.local_len - orig_indices.numel())))
            video_rows = min(plan.local_len, max(0, num_video - lo)) if num_tail else plan.local_len
            rows, rope = self.pre_adapter.forward_indexed(
                video=video_latents,
                text=text_embeds,
                coords=coords,
                orig_indices=orig_indices,
                video_rows=video_rows,
            )
            modality_ids = layout.modality_ids.index_select(0, orig_indices)
            rows = rows.to(self.param_dtype)

            grid = Magi2BlockGrid.from_arch_config(
                arch_config=arch,
                latent_thw=layout.video_latent_thw,
                num_tail_tokens=num_tail,
                num_pad_tokens=num_bucket_pad + plan.num_pad,
            )
            q_ranges, k_ranges = cached_ffa_ranges(grid=grid, device=rows.device)
            rows = self._run_blocks(rows, (rope, modality_ids, q_ranges, k_ranges))

            local_proj = self.post_adapter.project(rows, layout=layout, start=lo)
            projected = gather_packed_rows(local_proj, plan, self.sp_group)
            return projected.index_select(0, inverse[:num_video]), None

        return self._run_with_residency(run_once)
