# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 Preview MoE DiT wrapper with native SP/EP, torch.compile, and CPU offload."""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch import nn

from lightx2v.models.networks.magi2.base_model import Magi2DiTBase
from lightx2v.models.networks.magi2.layers import Magi2PostAdapter, Magi2PreAdapter, Magi2PreviewBlock
from lightx2v.models.networks.magi2.loader import Magi2ExpertShard, check_magi2_arch, load_dit_weights_from_dir
from lightx2v.models.networks.magi2.packing import (
    Magi2PreviewArchConfig,
    Magi2SegmentLayout,
    gather_packed_rows,
    local_row_range,
    pad_local_rows,
    sharded_cu_seqlens,
)


class Magi2PreviewModel(Magi2DiTBase):
    """40-layer multi-head MoE + 4-stream mHC DiT for MAGI-2 Stage 1 generation."""

    def __init__(
        self,
        *,
        checkpoint_dir: str,
        config: dict,
        arch_config: Magi2PreviewArchConfig | None = None,
        device: torch.device,
        param_dtype: torch.dtype = torch.bfloat16,
        sp_group: dist.ProcessGroup | None = None,
        ep_group: dist.ProcessGroup | None = None,
        initially_on_cpu: bool | None = None,
    ) -> None:
        super().__init__()
        self.arch_config = arch_config or Magi2PreviewArchConfig()
        self.param_dtype = param_dtype
        self.ep_group = ep_group
        overlap_ep = bool(config.get("magi2_overlap_ep", True))

        check_magi2_arch(self.arch_config, checkpoint_dir)

        shard = Magi2ExpertShard.from_group(
            ep_group=ep_group,
            num_heads=self.arch_config.moe_num_heads,
            num_experts=self.arch_config.moe_num_experts,
        )

        with torch.device("meta"):
            self.pre_adapter = Magi2PreAdapter(self.arch_config)
            self.blocks = nn.ModuleList(
                [
                    Magi2PreviewBlock(
                        self.arch_config,
                        layer_idx=layer_idx,
                        sp_group=sp_group,
                        ep_group=ep_group,
                        overlap_ep=overlap_ep,
                    )
                    for layer_idx in range(self.arch_config.num_layers)
                ]
            )
            self.post_adapter = Magi2PostAdapter(self.arch_config)

        cpu_offload = bool(config.get("cpu_offload", False))
        if initially_on_cpu is None:
            initially_on_cpu = cpu_offload
        load_device = torch.device("cpu") if initially_on_cpu else device

        load_dit_weights_from_dir(
            self,
            checkpoint_dir=checkpoint_dir,
            is_preview=True,
            shard=shard,
            param_dtype=param_dtype,
            device=load_device,
            pin_cpu=cpu_offload and initially_on_cpu,
            max_workers=int(config.get("magi2_load_workers", 8)),
        )
        stage_offload_names = self._select_stage_offload_names(config) if (config.get("stage_offload", False) and not cpu_offload) else None
        self.init_residency(
            config=config,
            arch_config=self.arch_config,
            device=device,
            sp_group=sp_group,
            initially_on_cpu=initially_on_cpu,
            stage_offload_names=stage_offload_names,
        )
        self._log_param_summary(f"preview (ep={shard.ep_size})", self)

    def _select_stage_offload_names(self, config: dict) -> list[str]:
        budget_bytes = int(float(config.get("magi2_resident_budget_gb", 24.0)) * (1024**3))
        named = dict(self.named_parameters())
        total_bytes = sum(t.numel() * t.element_size() for t in named.values())
        if total_bytes <= budget_bytes:
            return []
        selected: list[str] = []
        remaining = total_bytes
        for layer_idx in reversed(range(self.arch_config.num_layers)):
            for suffix in ("mlp.moe_mlp.experts.w13_weight", "mlp.moe_mlp.experts.w2"):
                key = f"blocks.{layer_idx}.{suffix}"
                if key in named and remaining > budget_bytes:
                    selected.append(key)
                    remaining -= named[key].numel() * named[key].element_size()
        return selected

    def infer_block(
        self,
        block: nn.Module,
        streams: torch.Tensor,
        rope: torch.Tensor,
        modality_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        used_tokens: int,
        is_single_seq: bool = True,
    ) -> torch.Tensor:
        return block(
            streams,
            rope=rope,
            modality_ids=modality_ids,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            used_tokens=used_tokens,
            is_single_seq=is_single_seq,
        )

    @torch.no_grad()
    def forward(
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
            plan, row_range = local_row_range(layout.total_tokens, self.sp_group)
            rows, rope = self.pre_adapter(
                video=video_latents,
                audio=audio_latents,
                text=text_embeds,
                layout=layout,
                coords=coords,
                timestep=timestep,
                ref_patches=ref_patches,
                ref_special=ref_special,
                row_range=row_range,
            )
            modality_ids = layout.modality_ids[row_range[0] : row_range[1]] if row_range is not None else layout.modality_ids
            rows = rows.to(self.param_dtype)
            rows, rope, modality_ids = pad_local_rows(plan, rows, rope, modality_ids)
            cu_seqlens, max_seqlen, used_tokens = sharded_cu_seqlens(plan, rows.device)

            streams = rows.reshape(rows.shape[0], self.arch_config.num_stream, self.arch_config.hidden_size)
            streams = self._run_blocks(streams, (rope, modality_ids, cu_seqlens, max_seqlen, used_tokens, True))
            flat = streams.reshape(streams.shape[0], self.arch_config.residual_stream_dim)
            local_proj = self.post_adapter.project(flat)
            projected = gather_packed_rows(local_proj, plan, self.sp_group)
            return self.post_adapter(projected, layout=layout)

        return self._run_with_residency(run_once)

    @torch.no_grad()
    def forward_cfg_pair(
        self,
        *,
        video_latents: torch.Tensor,
        audio_latents: torch.Tensor | None,
        prompt_embeds: torch.Tensor,
        neg_embeds: torch.Tensor,
        layout_cond: Magi2SegmentLayout,
        coords_cond: torch.Tensor,
        timestep_cond: torch.Tensor,
        layout_uncond: Magi2SegmentLayout,
        coords_uncond: torch.Tensor,
        timestep_uncond: torch.Tensor,
        ref_patches: torch.Tensor | None = None,
        ref_special: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
        def run_once() -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
            len_c = layout_cond.total_tokens
            len_u = layout_uncond.total_tokens
            total = len_c + len_u
            plan, row_range = local_row_range(total, self.sp_group)
            lo, hi = row_range or (0, total)

            row_parts: list[torch.Tensor] = []
            rope_parts: list[torch.Tensor] = []
            mod_parts: list[torch.Tensor] = []

            if lo < len_c:
                c_hi = min(hi, len_c)
                r_c, rp_c = self.pre_adapter(
                    video=video_latents,
                    audio=audio_latents,
                    text=prompt_embeds,
                    layout=layout_cond,
                    coords=coords_cond,
                    timestep=timestep_cond,
                    ref_patches=ref_patches,
                    ref_special=ref_special,
                    row_range=(lo, c_hi),
                )
                row_parts.append(r_c)
                rope_parts.append(rp_c)
                mod_parts.append(layout_cond.modality_ids[lo:c_hi])

            if hi > len_c:
                u_lo = max(0, lo - len_c)
                u_hi = min(len_u, hi - len_c)
                if u_lo < u_hi:
                    r_u, rp_u = self.pre_adapter(
                        video=video_latents,
                        audio=audio_latents,
                        text=neg_embeds,
                        layout=layout_uncond,
                        coords=coords_uncond,
                        timestep=timestep_uncond,
                        ref_patches=ref_patches,
                        ref_special=ref_special,
                        row_range=(u_lo, u_hi),
                    )
                    row_parts.append(r_u)
                    rope_parts.append(rp_u)
                    mod_parts.append(layout_uncond.modality_ids[u_lo:u_hi])

            rows = row_parts[0] if len(row_parts) == 1 else torch.cat(row_parts, dim=0)
            rope = rope_parts[0] if len(rope_parts) == 1 else torch.cat(rope_parts, dim=0)
            modality_ids = mod_parts[0] if len(mod_parts) == 1 else torch.cat(mod_parts, dim=0)
            rows = rows.to(self.param_dtype)
            rows, rope, modality_ids = pad_local_rows(plan, rows, rope, modality_ids)

            if plan.num_pad == 0:
                cu_seqlens = torch.tensor([0, len_c, total], dtype=torch.int32, device=rows.device)
            else:
                cu_seqlens = torch.tensor([0, len_c, total, total + plan.num_pad], dtype=torch.int32, device=rows.device)
            max_seqlen = max(len_c, len_u, plan.num_pad)

            streams = rows.reshape(rows.shape[0], self.arch_config.num_stream, self.arch_config.hidden_size)
            streams = self._run_blocks(streams, (rope, modality_ids, cu_seqlens, max_seqlen, total, False))
            flat = streams.reshape(streams.shape[0], self.arch_config.residual_stream_dim)
            local_proj = self.post_adapter.project(flat)
            projected = gather_packed_rows(local_proj, plan, self.sp_group)
            cond_v, cond_a = self.post_adapter(projected[:len_c], layout=layout_cond)
            uncond_v, uncond_a = self.post_adapter(projected[len_c:total], layout=layout_uncond)
            return cond_v, cond_a, uncond_v, uncond_a

        return self._run_with_residency(run_once)
