# SPDX-License-Identifier: Apache-2.0
"""Block-local storage for replicated BF16 projections in official MAGI-2."""

from contextlib import contextmanager

import torch
import torch.distributed as dist


class DenseShardManager:
    """Gather one packed block on the compute stream. EP tensors and FP32 parameters stay untouched."""

    @classmethod
    def from_config(cls, config, sp_group):
        enabled = config.get("dense_weight_sharding", False)
        if not isinstance(enabled, bool):
            raise ValueError("dense_weight_sharding must be a boolean")
        if not enabled:
            return None
        if not config.get("cpu_offload") or config.get("offload_granularity", "block") != "block":
            raise ValueError("dense_weight_sharding requires block offload")
        if config.get("dit_quantized") or config.get("dit_quant_scheme") not in (None, "Default"):
            raise ValueError("dense_weight_sharding requires unquantized BF16 weights")
        mesh = config.get("magi2_attn_mesh")
        group = mesh.get_group("ulysses") if mesh is not None else sp_group
        if group is None:
            raise ValueError("dense_weight_sharding requires a sequence parallel group")
        return cls(group)

    def __init__(self, group):
        self.group = group
        self.size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        if self.size < 2 or not 0 <= self.rank < self.size:
            raise ValueError("dense_weight_sharding requires at least two participating ranks")
        self.shards = {}
        self.layouts = {}
        self.buffer = None

    @torch.no_grad()
    def shard(self, index, block):
        # Pack in storage order. Default MM weights are transposed views of checkpoint matrices.
        entries = []
        total = 0
        for _, leaf in block.named_weight_leaves():
            w = getattr(leaf, "weight", None)
            if not hasattr(leaf, "base_attrs") or w is None or w.ndim != 2 or w.dtype != torch.bfloat16:
                continue
            if not (w.is_contiguous() or w.t().is_contiguous()):
                raise ValueError(f"Non-dense BF16 projection in MAGI-2 block {index}")
            entries.append((leaf, total, w.shape, w.stride()))
            total += w.numel()
        if not total or total % self.size:
            raise ValueError(f"Cannot split {total} BF16 elements of block {index} across {self.size} ranks")

        width = total // self.size
        start = self.rank * width
        local = entries[0][0].weight.new_empty(width)
        for leaf, offset, _, _ in entries:
            w = leaf.weight
            flat = (w if w.is_contiguous() else w.t()).view(-1)
            lo = max(start, offset)
            length = max(0, min(start + width, offset + flat.numel()) - lo)
            # Each leaf owns a (possibly empty) view, so normal weight accounting counts the shard once.
            part = local.narrow(0, lo - start if length else 0, length)
            if length:
                part.copy_(flat.narrow(0, lo - offset, length))
            leaf.weight = part
        self.shards[index] = local
        self.layouts[index] = entries

    def prepare(self):
        if self.shards:
            largest = max(self.shards.values(), key=torch.Tensor.numel)
            with torch.inference_mode(False):
                self.buffer = largest.new_empty(largest.numel() * self.size)

    @contextmanager
    def materialize(self, index):
        local = self.shards[index]
        full = self.buffer[: local.numel() * self.size]
        dist.all_gather_into_tensor(full, local, group=self.group)
        saved = []
        try:
            for leaf, offset, shape, stride in self.layouts[index]:
                saved.append((leaf, leaf.weight))
                leaf.weight = full.as_strided(shape, stride, offset)
            yield
        finally:
            for leaf, part in saved:
                leaf.weight = part

    def close(self):
        self.buffer = None
        self.layouts.clear()
        self.shards.clear()
