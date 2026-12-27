"""Frame-slot caches for RelayVSR's unrotated Wan and Flash keys/values."""

import weakref

import torch

from .base import BaseKVCachePool
from .offload import KVCacheOffload


def _unregister_host(tensor):
    torch.cuda.check_error(torch.cuda.cudart().cudaHostUnregister(tensor.data_ptr()))


class FrameRingHostBuffer:
    """Keep one pinned allocation per runner, without retaining GPU rings or frame state."""

    def __init__(self):
        self._key = None
        self._tensor = None
        self._unregister = None

    def acquire(self, resolution, shape, dtype):
        key = (resolution, shape, dtype)
        if self._key != key:
            # Release the previous resolution before allocating the next, including during warmup.
            self.close()
            tensor = torch.empty(shape, dtype=dtype, device="cpu")
            torch.cuda.check_error(torch.cuda.cudart().cudaHostRegister(tensor.data_ptr(), tensor.nbytes, 0))
            self._unregister = weakref.finalize(self, _unregister_host, tensor)
            self._unregister.atexit = False
            self._tensor = tensor
            self._key = key
        return self._tensor

    def close(self):
        if self._unregister is not None:
            self._unregister()
            self._unregister = self._tensor = self._key = None


class _FrameRingTransfer:
    """Copy only the history read by attention and the frame written by the block."""

    def __init__(self, pool, num_layers, frames, host_buffer, resolution):
        self.rings = [(pool.k_cache(i), pool.v_cache(i)) for i in range(2)]
        self.tokens_per_frame = pool.cache_size // frames
        self.host_buffer = host_buffer if host_buffer is not None else FrameRingHostBuffer()
        # Each request starts at slot zero with no visible history, so old contents need no clearing.
        self.host = self.host_buffer.acquire(resolution, (num_layers, 2, *self.rings[0][0].shape), pool.dtype)

    def ring(self, layer):
        return self.rings[layer % 2]

    def load(self, layer):
        # The current slot is overwritten before the block reads the visible prefix.
        start = self.slot * self.tokens_per_frame
        end = start + self.tokens_per_frame
        for gpu, cpu in zip(self.ring(layer), self.host[layer], strict=True):
            if start:
                gpu[:start].copy_(cpu[:start], non_blocking=True)
            if end < self.visible:
                gpu[end : self.visible].copy_(cpu[end : self.visible], non_blocking=True)

    def save(self, layer, slot):
        region = slice(slot * self.tokens_per_frame, (slot + 1) * self.tokens_per_frame)
        for gpu, cpu in zip(self.ring(layer), self.host[layer], strict=True):
            cpu[region].copy_(gpu[region], non_blocking=True)


class FrameRingKVCachePool(BaseKVCachePool):
    """Keep all layers resident or alternate two GPU rings over CPU-backed history."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._init_kv_buffer()
        self.transfer = None
        self.offloads = ()

    def offload(self, num_layers, frames, *, host_buffer=None, resolution=None):
        self.transfer = _FrameRingTransfer(self, num_layers, frames, host_buffer, resolution)
        self.write_stream = torch.cuda.Stream(device=self.device)
        self.offloads = tuple(KVCacheOffload(num_layers, (num_layers,), self.device, self.transfer.load, lambda layer: (layer,)) for _ in self.transfer.rings)

    def stage(self, layer, slot, visible):
        if not self.offloads:
            return self.k_cache(layer), self.v_cache(layer)
        self.transfer.slot, self.transfer.visible = slot, visible
        if layer == 0:
            # Keep the rings alive if a block fails before it schedules writeback.
            compute = torch.cuda.current_stream(self.device)
            self._k_buffer.record_stream(compute)
            self._v_buffer.record_stream(compute)
            for first, offload in enumerate(self.offloads):
                offload.prefetch(first)
        self.offloads[layer % 2].begin_layer(layer)
        return self.transfer.ring(layer)

    def save_slot(self, layer, slot):
        if not self.offloads:
            return
        # Release this ring only after D2H. Its next load overlaps the opposite ring's block.
        offload = self.offloads[layer % 2]
        self.write_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.write_stream):
            self.transfer.save(layer, slot)
            offload.record_write(layer)
            offload.end_layer(layer, next_prefetch=layer + 2)

    def sync_all(self):
        if self.offloads:
            for offload in self.offloads:
                offload.stream.synchronize()
            self.write_stream.synchronize()

    def close(self):
        self.sync_all()
        self.offloads = ()
        self.transfer = None

    def update(self, k, v, layer_id, frame_index):
        span = k.shape[0]
        if self.cache_size % span:
            raise ValueError("Frame cache capacity must be a multiple of the frame token count")
        frames = self.cache_size // span
        slot = frame_index % frames
        start = slot * span
        visible = min(frame_index + 1, frames) * span
        keys, values = self.stage(layer_id, slot, visible)
        keys[start : start + span].copy_(k)
        values[start : start + span].copy_(v)
        keys, values = keys[:visible], values[:visible]
        if self.offloads:
            # Unlike run_block, update's caller reads the result after the ring is released.
            keys, values = keys.clone(), values.clone()
        self.save_slot(layer_id, slot)
        return keys, values
