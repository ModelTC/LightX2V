# SPDX-License-Identifier: Apache-2.0
"""Keep MAGI-2 projections stacked and read only local rows on MLU."""

import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import torch
import torch.distributed as dist
from loguru import logger
from safetensors import safe_open

from lightx2v.models.networks.magi2.checkpoint_io import (
    _OFFICIAL_EP_SHARD_SUFFIXES,
    _interleave_grouped_gate_up,
    _read_rows,
    checkpoint_shapes,
    is_official_fp32_key,
    map_official_key,
)

from .safetensors_prefetch import staged_files


def checkpoint_weight_sizes(checkpoint_dir, shard, linear_size):
    """Local uncompressed sizes for the stacked BF16 block residency budget."""
    adapters = 0
    blocks = defaultdict(int)
    for source, shape in checkpoint_shapes(checkpoint_dir).items():
        name = map_official_key(source)
        dtype = torch.float32 if is_official_fp32_key(name) else torch.bfloat16
        nbytes = math.prod(shape) * dtype.itemsize
        if not name.startswith("blocks."):
            adapters += nbytes
            continue
        if name.endswith(_OFFICIAL_EP_SHARD_SUFFIXES):
            nbytes //= shard.ep_size
        elif dtype == torch.bfloat16:
            nbytes //= linear_size
        blocks[int(name.split(".", 2)[1])] += nbytes
    return adapters, blocks


class MluCheckpoint:
    def __init__(self, config, shard, sp_group, linear_group, *, arch, unpinned_cpu):
        self.arch = arch
        self.row_range = shard.row_range
        self.sp_group = sp_group
        self.linear_rank = dist.get_rank(linear_group) if linear_group is not None else 0
        self.linear_size = dist.get_world_size(linear_group) if linear_group is not None else 1
        self.max_workers = int(config.get("load_workers", 8))
        self.readers = config.get("magi2_direct_io_workers", 0)
        if self.readers and unpinned_cpu:
            logger.warning("Skipping direct reads for unpinned CPU weights")
            self.readers = 0

    def _gate_up_modalities(self, name):
        if name.endswith(".mlp.up_gate_proj.weight"):
            index = int(name.split(".", 2)[1])
            return self.arch.num_modality if index in self.arch.mm_layers else 1
        if name.endswith(".mlp.shared_expert_fc1.weight"):
            return 1
        if name.endswith(".mlp.modality_specific_shared_expert_fc1.weight"):
            return self.arch.num_modality
        return 0

    def prepare(self, units, unit_names, ep_suffixes, stack):
        multi_shard = any(len(files) != 1 for files in units.values())
        if self.readers and multi_shard:
            logger.warning("Skipping direct reads for multi-shard units")
            self.readers = 0
        if not self.readers and self.linear_size == 1:
            # The standard reader already handles expert parallelism.
            return None

        def read_entries(handle, entries):
            out = {}
            for source, target in entries:
                rows = None
                if target.removesuffix("_scale").endswith(ep_suffixes):
                    rows = self.row_range
                elif self.linear_size > 1 and not is_official_fp32_key(target):
                    total = handle.get_slice(source).get_shape()[0]
                    count, remainder = divmod(total, self.linear_size)
                    if remainder:
                        raise ValueError(f"Cannot shard {source} across {self.linear_size} ranks")
                    start = self.linear_rank * count
                    rows = (start, start + count)
                    modalities = self._gate_up_modalities(target)
                    if modalities:
                        # Shards can cross modality boundaries or split a gate/up pair.
                        # Permute row numbers, then copy only local rows from the mmap.
                        indices = torch.arange(total, device="cpu").view(-1, 1)
                        order = _interleave_grouped_gate_up(indices, num_modality=modalities).flatten()
                        out[target] = handle.get_tensor(source).index_select(0, order[start : start + count])
                        continue
                out[target] = _read_rows(handle, source, row_range=rows)
            return out

        def read_shard(item):
            path, entries = item
            with safe_open(path, framework="pt") as handle:
                return read_entries(handle, entries)

        if multi_shard:
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=self.max_workers))
            return ({key: value for shard in pool.map(read_shard, units[name].items()) for key, value in shard.items()} for name in unit_names)

        paths = (path for name in unit_names for path in units[name])
        open_shard = stack.enter_context(staged_files(paths, readers=self.readers, group=self.sp_group))
        # Keep each mapping alive until the caller finishes copying or encoding
        # its views. The outer stack also closes the last file on failure or EOF.
        current = stack.enter_context(ExitStack())

        def read_unit(name):
            current.close()
            path, entries = next(iter(units[name].items()))
            handle = current.enter_context(open_shard(path, framework="pt"))
            return read_entries(handle, entries)

        return map(read_unit, unit_names)

    def pack(self, index, raw):
        # The grouped expert GEMM takes contiguous gate and up halves. Sharded
        # linear projections already have their final row order from prepare().
        packed = {}
        for name in list(raw):
            if name.endswith(".moe_mlp.experts.w13_weight") or (self.linear_size > 1 and self._gate_up_modalities(name)):
                tensor = raw.pop(name)
                if tensor.dtype != torch.bfloat16:
                    raise ValueError(f"{name}: expected {torch.bfloat16}, got {tensor.dtype}")
                packed[name] = tensor
        return packed
