# SPDX-License-Identifier: Apache-2.0
"""Rank-private HIP host registrations for streamed weights."""

import ctypes
import mmap
import os

import psutil
import torch
from loguru import logger

from lightx2v.common.offload.block_slab import build_block_slab_layout, carve_block_slab


def _load_hip():
    hip = ctypes.CDLL("libamdhip64.so")
    hip.hipHostRegister.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint)
    hip.hipHostRegister.restype = ctypes.c_int
    hip.hipHostUnregister.argtypes = (ctypes.c_void_p,)
    hip.hipHostUnregister.restype = ctypes.c_int
    hip.hipGetLastError.argtypes = ()
    hip.hipGetLastError.restype = ctypes.c_int
    return hip


class HygonHostCache:
    """Copy directly into independent mappings, never register a file-backed checkpoint view."""

    def __init__(self, device: torch.device, rank_bytes: int, *, reserve_gib: int | None = None):
        self.device = device
        self._registered = {}
        self._hip = None
        self._enabled = False
        self._dense_bytes = 0
        # Budget all local workers together and leave room for non-expert weights and activations.
        local_ranks = int(os.environ.get("LOCAL_WORLD_SIZE", torch.cuda.device_count() or 1))
        available = psutil.virtual_memory().available
        if reserve_gib is not None and (type(reserve_gib) is not int or reserve_gib <= 0):
            raise ValueError("magi2_hygon_pin_reserve_gib must be a positive integer")
        # On a dedicated node we can reserve a fixed allowance for the text encoder and runtime.
        budget = int(0.85 * available) if reserve_gib is None else max(0, available - reserve_gib * 2**30)
        # Reserve all expert pages up front, even though loading alternates between experts and dense slabs.
        self._dense_budget = budget // local_ranks - rank_bytes
        if self._dense_budget < 0:
            logger.warning(f"[magi2] skipping HIP registration: {rank_bytes * local_ranks / 2**30:.1f} GiB of experts, {available / 2**30:.1f} GiB available on this host")
            return
        try:
            self._hip = _load_hip()
            self._enabled = True
        except (OSError, AttributeError) as error:
            logger.warning(f"[magi2] HIP host registration unavailable: {error}")

    @property
    def registered_bytes(self) -> int:
        return sum(t.nbytes for t in self._registered.values())

    @property
    def dense_bytes(self) -> int:
        return self._dense_bytes

    def _register(self, host: torch.Tensor) -> None:
        ptr = host.data_ptr()
        code = self._hip.hipHostRegister(ptr, host.nbytes, 0)
        if code:
            self._hip.hipGetLastError()
            raise OSError(f"hipHostRegister({host.nbytes} bytes) returned {code}")
        self._registered[ptr] = host

    def materialize_dense(self, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Register one mixed-dtype slab per block, publishing views only after successful registration."""
        if not self._enabled or not tensors or self._dense_budget == 0:
            return tensors
        layout = build_block_slab_layout(tensors, alignment=mmap.PAGESIZE)
        if layout.nbytes > self._dense_budget:
            self._dense_budget = 0
            logger.warning("[magi2] keeping remaining dense weights pageable to reserve room for experts")
            return tensors
        try:
            mapping = mmap.mmap(-1, layout.nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANON)
            raw = torch.frombuffer(mapping, dtype=torch.uint8)
            views = carve_block_slab(raw, layout)
            for name, view in views.items():
                view.copy_(tensors[name])
            self._register(raw)
        except (OSError, MemoryError, ctypes.ArgumentError) as error:
            self._dense_budget = 0
            logger.warning(f"[magi2] using pageable memory for remaining dense blocks: {error}")
            return tensors
        self._dense_budget -= layout.nbytes
        self._dense_bytes += layout.nbytes
        return views

    def materialize(self, source: torch.Tensor) -> torch.Tensor:
        """Return a contiguous tensor. Preserve earlier registrations if the driver hits a limit."""
        if not self._enabled or source.dtype != torch.bfloat16 or source.device.type != "cpu":
            return source.contiguous()
        size = source.nbytes
        if not size or size % mmap.PAGESIZE:
            return source.contiguous()
        try:
            # frombuffer retains the mapping for the storage lifetime, including reshaped views.
            mapping = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANON)
            host = torch.frombuffer(mapping, dtype=source.dtype).view(source.shape)
            host.copy_(source)
            self._register(host)
        except (OSError, MemoryError, ctypes.ArgumentError) as error:
            self._enabled = False
            logger.warning(f"[magi2] using pageable memory for remaining experts: {error}")
            return source.contiguous()
        return host

    def close(self) -> None:
        self._enabled = False
        if not self._registered:
            return
        torch.cuda.synchronize(self.device)
        for ptr in list(self._registered):
            code = self._hip.hipHostUnregister(ptr)
            if code:
                self._hip.hipGetLastError()
                logger.warning(f"[magi2] hipHostUnregister returned {code}, retaining mapping for retry")
                continue
            host = self._registered.pop(ptr)
            if host.dtype == torch.uint8:
                self._dense_bytes -= host.nbytes
