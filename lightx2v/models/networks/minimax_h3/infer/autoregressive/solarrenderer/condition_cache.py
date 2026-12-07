"""Request-local, position-aware Solar conditioning K/V storage."""

import torch

from .kv_cache import _attention


class SolarConditionCache:
    def __init__(self):
        self.layers = {}
        self.chunk = None
        self.capacity = 0
        self.ids = torch.empty(0, dtype=torch.long)
        self.positions = torch.empty((0, 3), dtype=torch.float64)
        self.times = torch.empty(0)
        self.tags = torch.empty(0, dtype=torch.long)
        self.ready = False
        self.dependencies = None
        self.rebuilds = 0

    def prepare(self, scheduler):
        if self.chunk == scheduler.chunk_index:
            return
        layout = scheduler.layout_cpu
        start, stop = scheduler.target_span
        ids = scheduler.source_rows[:start]
        positions = layout.position_ids[:start]
        times = torch.from_numpy(scheduler.row_times[:start])
        tags = layout.token_tags[:start]
        old = {int(token): index for index, token in enumerate(self.ids.tolist())} if self.ready else {}
        pairs = [(old[int(token)], index) for index, token in enumerate(ids.tolist()) if int(token) in old]
        src = torch.tensor([a for a, _ in pairs], dtype=torch.long)
        dst = torch.tensor([b for _, b in pairs], dtype=torch.long)
        # Any retained condition with changed positions/modulation invalidates
        # dependent layers too. Re-rotating cached K alone is not sufficient.
        changed = any(not torch.equal(before[src], after[dst]) for before, after in ((self.positions, positions), (self.times, times), (self.tags, tags)))
        per_frame = scheduler.height * scheduler.width // 4
        capacity = (
            scheduler.full_layout.text_indices.numel()
            + (scheduler.full_layout.num_condition_video_rows - scheduler.frames * per_frame)
            + layout.audio_indices.numel()
            + (min(scheduler.frames, 30) + min(scheduler.frames, 5) + min(scheduler.frames, 25)) * per_frame
        )
        text_count = scheduler.full_layout.text_indices.numel()
        first_start = text_count + scheduler.frames * per_frame
        audio_start = text_count + scheduler.full_layout.num_condition_video_rows
        static_ids = ids[(ids < text_count) | ((ids >= first_start) & (ids < audio_start))]
        dependencies = (tuple(static_ids.tolist()), tuple(scheduler.source_rows[layout.audio_indices].tolist()))
        changed = changed or dependencies != self.dependencies
        if capacity > self.capacity:
            self.layers.clear()
        if changed or capacity > self.capacity:
            src, dst = src[:0], dst[:0]
            self.rebuilds += 1
        else:
            if self.layers:
                device = next(iter(self.layers.values()))[0].device
                source, destination = src.to(device), dst.to(device)
                for key, value in self.layers.values():
                    key.index_copy_(0, destination, key.index_select(0, source))
                    value.index_copy_(0, destination, value.index_select(0, source))
        self.dependencies = dependencies
        self.capacity = max(capacity, self.capacity)
        self.ids, self.positions, self.times, self.tags = ids.clone(), positions.clone(), times.clone(), tags.clone()
        missing = torch.ones(stop, dtype=torch.bool)
        missing[dst] = False
        self.first_rows = missing.nonzero().flatten()
        self.target_rows = torch.arange(start, stop)
        self.chunk, self.ready = scheduler.chunk_index, False
        self.history_loaded = set()

    def select(self, scheduler):
        self.prepare(scheduler)
        rows = self.target_rows if self.ready else self.first_rows
        segments = []
        for row in scheduler.segment_plan.tolist():
            start, stop = torch.searchsorted(rows, torch.tensor(row[:2])).tolist()
            if start != stop:
                segments.append((start, stop, bool(row[2]), tuple(zip(row[4 : 4 + 2 * row[3] : 2], row[5 : 4 + 2 * row[3] : 2]))))
        return rows.to(scheduler.device), segments

    def attend(self, layer, query, key, value, pre, scheduler, backend):
        if layer not in self.layers:
            shape = (self.capacity, *key.shape[1:])
            self.layers[layer] = (key.new_empty(shape), value.new_empty(shape))
        stored_key, stored_value = self.layers[layer]
        length = scheduler.layout.sequence_length
        history_end = length + pre.history_key.shape[0]
        if history_end > self.capacity:
            raise RuntimeError("Solar condition/history storage exceeds its prepared capacity")
        stored_key.index_copy_(0, pre.condition_rows, key)
        stored_value.index_copy_(0, pre.condition_rows, value)
        if layer not in self.history_loaded:
            stored_key[length:history_end].copy_(pre.history_key)
            stored_value[length:history_end].copy_(pre.history_value)
            self.history_loaded.add(layer)
        output = torch.empty_like(query)
        attention = _attention(backend)
        for start, stop, history, spans in pre.condition_segments:
            if history:
                k, v = stored_key[:history_end], stored_value[:history_end]
            elif len(spans) == 1:
                a, b = spans[0]
                k, v = stored_key[a:b], stored_value[a:b]
            else:
                k = torch.cat([stored_key[a:b] for a, b in spans])
                v = torch.cat([stored_value[a:b] for a, b in spans])
            result = attention.apply(q=query[start:stop].contiguous(), k=k, v=v, causal=False)
            output[start:stop].copy_(result.reshape_as(output[start:stop]))
        if scheduler.clean_phase:
            start, stop = scheduler.target_span
            pre.write_key.copy_(stored_key[start:stop])
            pre.write_value.copy_(stored_value[start:stop])
        return output
