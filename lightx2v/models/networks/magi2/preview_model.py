# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 Preview MoE DiT wrapper with native SP/EP, torch.compile, and CPU offload."""

from __future__ import annotations

from itertools import chain

import torch
import torch.distributed as dist
from loguru import logger
from torch import nn

from lightx2v.models.networks.magi2.arch_config import Magi2PreviewArchConfig
from lightx2v.models.networks.magi2.base_model import Magi2DiTBase
from lightx2v.models.networks.magi2.layers import Magi2PostAdapter, Magi2PreAdapter, Magi2PreviewBlock
from lightx2v.models.networks.magi2.loader import (
    Magi2ExpertShard,
    _fp32_param_names,
    check_magi2_arch,
    load_dit_weights_from_dir,
    resolve_preview_arch_config,
)
from lightx2v.models.networks.magi2.packing import (
    Magi2SegmentLayout,
    gather_packed_rows,
    local_row_range,
    pad_local_rows,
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
        self.arch_config = arch_config or resolve_preview_arch_config(checkpoint_dir, config)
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
        offload_granularity = config.get("offload_granularity", "model") if cpu_offload else "resident"
        block_resident_gb = float(config.get("magi2_block_resident_gb", 0.0)) if (cpu_offload and offload_granularity == "block") else 0.0
        resident_blocks: frozenset[int] = frozenset()
        adapters_on_device = False

        if block_resident_gb > 0.0:
            resident_blocks, adapters_on_device = self._select_block_offload_residency(block_resident_gb, param_dtype)

        if initially_on_cpu is None:
            initially_on_cpu = cpu_offload and not (adapters_on_device and len(resident_blocks) == len(self.blocks))
        use_hybrid = cpu_offload and offload_granularity == "block" and (adapters_on_device or bool(resident_blocks))
        pin_cpu_weights = bool(config.get("magi2_pin_cpu_weights", not use_hybrid))
        load_device = device if (not initially_on_cpu or use_hybrid) else torch.device("cpu")

        if block_resident_gb > 0.0:
            self._log_block_offload_plan(block_resident_gb, param_dtype, resident_blocks, pin_cpu_weights=pin_cpu_weights)

        load_dit_weights_from_dir(
            self,
            checkpoint_dir=checkpoint_dir,
            is_preview=True,
            shard=shard,
            param_dtype=param_dtype,
            device=load_device,
            pin_cpu=cpu_offload and (initially_on_cpu or use_hybrid) and pin_cpu_weights,
            max_workers=int(config.get("magi2_load_workers", 8)),
            resident_block_indices=resident_blocks if use_hybrid else None,
            adapters_on_device=adapters_on_device if use_hybrid else None,
        )
        stage_offload_names = self._select_stage_offload_names(config) if (config.get("stage_offload", False) and not cpu_offload) else None
        self.init_residency(
            config=config,
            arch_config=self.arch_config,
            device=device,
            sp_group=sp_group,
            initially_on_cpu=initially_on_cpu,
            stage_offload_names=stage_offload_names,
            resident_block_indices=resident_blocks,
            adapters_on_device=adapters_on_device,
        )
        self._log_param_summary(f"preview (ep={shard.ep_size})", self)

    def _select_block_offload_residency(self, budget_gb: float, param_dtype: torch.dtype) -> tuple[frozenset[int], bool]:
        budget_bytes = int(budget_gb * (1024**3))
        if budget_bytes <= 0:
            return frozenset(), False

        fp32_names = _fp32_param_names(self)

        def _mod_bytes(prefix: str, mod: nn.Module) -> int:
            total = 0
            for name, t in chain(mod.named_parameters(), mod.named_buffers()):
                full = f"{prefix}.{name}"
                elem_size = 4 if full in fp32_names else param_dtype.itemsize
                total += t.numel() * elem_size
            return total

        adapter_bytes = _mod_bytes("pre_adapter", self.pre_adapter) + _mod_bytes("post_adapter", self.post_adapter)
        if adapter_bytes > budget_bytes:
            return frozenset(), False

        remaining = budget_bytes - adapter_bytes
        mm_set = set(self.arch_config.mm_layers)
        mm_list = sorted(i for i in range(len(self.blocks)) if i in mm_set)
        main_list = sorted(i for i in range(len(self.blocks)) if i not in mm_set)

        block_bytes = {i: _mod_bytes(f"blocks.{i}", block) for i, block in enumerate(self.blocks)}
        resident: set[int] = set()
        slot_bytes = 0

        if mm_list:
            all_mm_bytes = sum(block_bytes[i] for i in mm_list)
            if all_mm_bytes <= remaining:
                resident.update(mm_list)
                remaining -= all_mm_bytes
            else:
                mm_slot = 2 * block_bytes[mm_list[0]]
                if mm_slot <= remaining:
                    slot_bytes += mm_slot
                    remaining -= mm_slot
                    for i in mm_list:
                        if block_bytes[i] <= remaining:
                            resident.add(i)
                            remaining -= block_bytes[i]

        if main_list:
            all_main_bytes = sum(block_bytes[i] for i in main_list)
            if all_main_bytes <= remaining:
                resident.update(main_list)
                remaining -= all_main_bytes
            else:
                main_unit = block_bytes[main_list[0]]
                main_slot = 2 * main_unit
                if main_slot <= remaining:
                    slot_bytes += main_slot
                    remaining -= main_slot
                    n_res = min(len(main_list), remaining // main_unit)
                    if n_res > 0:
                        for k in range(n_res):
                            resident.add(main_list[k * len(main_list) // n_res])
                        remaining -= n_res * main_unit

        return frozenset(resident), True

    def _log_block_offload_plan(
        self,
        budget_gb: float,
        param_dtype: torch.dtype,
        resident: frozenset[int],
        *,
        pin_cpu_weights: bool,
    ) -> None:
        fp32_names = _fp32_param_names(self)

        def _mod_bytes(prefix: str, mod: nn.Module) -> int:
            total = 0
            for name, t in chain(mod.named_parameters(), mod.named_buffers()):
                full = f"{prefix}.{name}"
                elem_size = 4 if full in fp32_names else param_dtype.itemsize
                total += t.numel() * elem_size
            return total

        adapter_bytes = _mod_bytes("pre_adapter", self.pre_adapter) + _mod_bytes("post_adapter", self.post_adapter)
        block_bytes = {i: _mod_bytes(f"blocks.{i}", block) for i, block in enumerate(self.blocks)}
        mm_set = set(self.arch_config.mm_layers)
        mm_off = [i for i in range(len(self.blocks)) if i in mm_set and i not in resident]
        main_off = [i for i in range(len(self.blocks)) if i not in mm_set and i not in resident]
        slot_bytes = (2 * block_bytes[mm_off[0]] if mm_off else 0) + (2 * block_bytes[main_off[0]] if main_off else 0)
        res_bytes = (adapter_bytes if resident or len(self.blocks) == 0 else 0) + sum(block_bytes[i] for i in resident)
        off_bytes = sum(block_bytes[i] for i in range(len(self.blocks)) if i not in resident)
        cpu_kind = "pinned CPU" if pin_cpu_weights else "CPU"
        logger.info(
            f"[magi2] hybrid block offload plan (budget={budget_gb:.1f} GiB): "
            f"resident={len(resident)}/{len(self.blocks)} blocks ({res_bytes / (1024**3):.2f} GiB + "
            f"{slot_bytes / (1024**3):.2f} GiB slots), offloaded={len(self.blocks) - len(resident)} blocks "
            f"({off_bytes / (1024**3):.2f} GiB {cpu_kind})"
        )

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
        used_tokens: int,
    ) -> torch.Tensor:
        return block(
            streams,
            rope=rope,
            modality_ids=modality_ids,
            used_tokens=used_tokens,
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

            streams = rows.reshape(rows.shape[0], self.arch_config.num_stream, self.arch_config.hidden_size)
            streams = self._run_blocks(streams, (rope, modality_ids, plan.orig_len))
            flat = streams.reshape(streams.shape[0], self.arch_config.residual_stream_dim)
            local_proj = self.post_adapter.project(flat)
            projected = gather_packed_rows(local_proj, plan, self.sp_group)
            return self.post_adapter(projected, layout=layout)

        return self._run_with_residency(run_once)
