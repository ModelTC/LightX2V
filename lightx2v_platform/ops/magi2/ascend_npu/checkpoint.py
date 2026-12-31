# SPDX-License-Identifier: Apache-2.0
"""Prepare MindIE weights while the shared loader streams one MAGI-2 block at a time."""

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

from .mindie_fused_mhmoe import (
    MINDIE_FUSED_BF16_MOE_BACKEND,
    MINDIE_FUSED_MOE_BACKEND,
    MINDIE_FUSED_W4A4_MOE_BACKEND,
    MINDIE_FUSED_W8A8_MOE_BACKEND,
    MINDIE_RAW_MOE_KEYS,
    prepare_mindie_bf16_moe_unit,
    quantize_mindie_moe_unit,
    quantize_mindie_w4a4_moe_unit,
    quantize_mindie_w8a8_moe_unit,
    validate_mindie_official_arch,
)

_PACK_MOE = {
    MINDIE_FUSED_MOE_BACKEND: quantize_mindie_moe_unit,
    MINDIE_FUSED_W8A8_MOE_BACKEND: quantize_mindie_w8a8_moe_unit,
    MINDIE_FUSED_W4A4_MOE_BACKEND: quantize_mindie_w4a4_moe_unit,
    MINDIE_FUSED_BF16_MOE_BACKEND: prepare_mindie_bf16_moe_unit,
}


class AscendCheckpoint:
    def __init__(self, config, arch, shard):
        self.arch = arch
        self.row_range = shard.row_range
        self.max_workers = int(config.get("load_workers", 8))
        self.fast_load = config.get("magi2_fast_load", False) or os.getenv("MAGI2_FAST_LOAD", "").strip().lower() in ("1", "true", "yes", "on")
        backend = config.get("magi2_moe_backend", "native")
        self.pack_moe = _PACK_MOE.get(backend)
        if self.pack_moe is not None:
            validate_mindie_official_arch(arch)

        self.moe = None
        if config.get("magi2_moe_quant_ckpt") is not None:
            from .offline_quant_ckpt import OfflineMindieMoeLoader

            kind = "w8a8" if backend == MINDIE_FUSED_W8A8_MOE_BACKEND else "mixed"
            self.moe = OfflineMindieMoeLoader(config["magi2_moe_quant_ckpt"], arch_config=arch, ep_row_range=self.row_range, kind=kind, max_workers=self.max_workers)

        self.attn = None
        if config.get("magi2_attn_quant_ckpt") is not None:
            from .offline_attn_ckpt import OfflineAttnQuantLoader

            self.attn = OfflineAttnQuantLoader(config["magi2_attn_quant_ckpt"], arch_config=arch, max_workers=self.max_workers)

    def prepare(self, units, unit_names, ep_suffixes, stack):
        """Skip BF16 reads for offline replacements before queuing any I/O."""
        if self.moe is not None or self.attn is not None:
            for index in range(self.arch.num_layers):
                prefix = f"blocks.{index}"
                drop = set()
                if self.moe is not None and index in self.arch.moe_layers:
                    drop.update(f"{prefix}.mlp.{name}" for name in MINDIE_RAW_MOE_KEYS)
                if self.attn is not None:
                    drop.update((f"{prefix}.attention.linear_qkv.weight", f"{prefix}.attention.linear_proj.weight"))
                shards = units.get(prefix, {})
                for path, entries in list(shards.items()):
                    kept = [entry for entry in entries if entry[1] not in drop]
                    if kept:
                        shards[path] = kept
                    else:
                        del shards[path]

        if not self.fast_load:
            return None
        from .fast_checkpoint_reader import FastSafetensorsReader

        reader = stack.enter_context(closing(FastSafetensorsReader()))
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=max(8, self.max_workers)))
        return self._prefetch(reader, pool, units, unit_names, ep_suffixes)

    def _prefetch(self, reader, pool, units, unit_names, ep_suffixes):
        def submit(unit):
            tasks = []
            for path, entries in units[unit].items():
                for source, target in entries:
                    rows = self.row_range if target.removesuffix("_scale").endswith(ep_suffixes) else None
                    tasks.append((reader.tensor_nbytes(path, source, rows), path, source, target, rows))
            tasks.sort(key=lambda task: task[0], reverse=True)
            return {target: pool.submit(reader.read, path, source, rows) for _, path, source, target, rows in tasks}

        if not unit_names:
            return
        pending = submit(unit_names[0])
        for index in range(len(unit_names)):
            current = pending
            pending = submit(unit_names[index + 1]) if index + 1 < len(unit_names) else None
            raw = {key: future.result() for key, future in current.items()}
            del current
            yield raw

    def pack(self, index, raw):
        if index is None:
            return None
        prefix = f"blocks.{index}"
        packed = {}
        if self.pack_moe is not None and index in self.arch.moe_layers:
            if self.moe is not None:
                leaves = self.moe.load_layer(index, with_log=index % 8 == 0)
                packed.update({f"{prefix}.mlp.mindie.{name}": tensor for name, tensor in leaves.items()})
            else:
                packed = self.pack_moe(
                    raw,
                    prefix=f"{prefix}.mlp",
                    hidden_size=self.arch.hidden_size,
                    moe_head_dim=self.arch.split_merge_dim // self.arch.moe_num_heads,
                    intermediate_size=self.arch.moe_expert_intermediate_size,
                    num_modality=self.arch.num_modality,
                )
        if self.attn is not None:
            leaves = self.attn.load_layer(index, with_log=index % 8 == 0)
            packed.update({f"{prefix}.{name}": tensor for name, tensor in leaves.items()})
        return packed
