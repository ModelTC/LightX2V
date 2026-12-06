"""Solar clean-history buffers and the segmented attention that reads/writes them."""

from functools import lru_cache

import torch

from lightx2v.utils.registry_factory import ATTN_WEIGHT_REGISTER


class SolarKVBuffer:
    """Keep five history chunks and one disjoint clean-commit destination.

    Each layer compacts at most once per chunk. The four denoising steps and
    clean commit share a contiguous history view without repeated torch.cat.
    Physical key order is identical to the uncached attention path.
    """

    def __init__(self, reference, capacity, heads, head_dim):
        self.key = reference.new_empty((capacity, heads, head_dim))
        self.value = torch.empty_like(self.key)
        self.chunks = []
        self.prepared_chunk = None
        self.history_rows = 0
        self.current_rows = 0

    def prepare(self, chunk, rows):
        if self.prepared_chunk == chunk:
            if rows != self.current_rows:
                raise RuntimeError("Solar KV chunk size changed within a chunk")
            return
        if self.prepared_chunk is not None and chunk != self.prepared_chunk + 1:
            raise RuntimeError("Solar KV chunks must be processed in order")
        dropped = sum(n for index, n in self.chunks if index < chunk - 5)
        kept = [(index, n) for index, n in self.chunks if index >= chunk - 5]
        count = sum(n for _, n in kept)
        if dropped:
            # Disjoint source/destination slices avoid a full-history clone.
            # Copy left to right so a subsequent source is never overwritten.
            for start in range(0, count, dropped):
                stop = min(start + dropped, count)
                self.key[start:stop].copy_(self.key[start + dropped : stop + dropped])
                self.value[start:stop].copy_(self.value[start + dropped : stop + dropped])
        if count + rows > self.key.shape[0]:
            raise RuntimeError("Solar KV history exceeds its request capacity")
        self.chunks = kept
        self.history_rows, self.current_rows = count, rows
        self.prepared_chunk = chunk

    def views(self, clean):
        end = self.history_rows
        write_end = end + self.current_rows if clean else end
        return self.key[:end], self.value[:end], self.key[end:write_end], self.value[end:write_end]

    def commit(self):
        if self.chunks and self.chunks[-1][0] == self.prepared_chunk:
            raise RuntimeError("Solar KV chunk was committed twice")
        self.chunks.append((self.prepared_chunk, self.current_rows))
        offset = 0
        views = {}
        for chunk, rows in self.chunks:
            views[chunk] = (self.key[offset : offset + rows], self.value[offset : offset + rows])
            offset += rows
        return views


@lru_cache
def _attention(backend):
    return ATTN_WEIGHT_REGISTER[backend]()


@torch.library.custom_op("lightx2v_solar::segment_attention", mutates_args=("write_key", "write_value"))
def segment_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    history_key: torch.Tensor,
    history_value: torch.Tensor,
    plan: torch.Tensor,
    write_key: torch.Tensor,
    write_value: torch.Tensor,
    backend: str,
) -> torch.Tensor:
    output = torch.empty_like(query)
    attention = _attention(backend)
    for row in plan.tolist():
        start, stop, history, count = row[:4]
        spans = list(zip(row[4 : 4 + 2 * count : 2], row[5 : 4 + 2 * count : 2]))
        keys = [key[a:b] for a, b in spans]
        values = [value[a:b] for a, b in spans]
        if history and history_key.shape[0]:
            keys.append(history_key)
            values.append(history_value)
        attended = attention.apply(q=query[start:stop].contiguous(), k=torch.cat(keys).contiguous(), v=torch.cat(values).contiguous(), causal=False)
        output[start:stop].copy_(attended.reshape(stop - start, query.shape[1], query.shape[2]))
        if history and write_key.shape[0]:
            write_key.copy_(key[start:stop])
            write_value.copy_(value[start:stop])
    return output


@segment_attention.register_fake
def _segment_attention_fake(query, key, value, history_key, history_value, plan, write_key, write_value, backend):
    return torch.empty_like(query)
