# SPDX-License-Identifier: Apache-2.0
"""Host storage and offline FP8 checkpoint loading for MAGI-2 on MUSA."""

from __future__ import annotations

import ctypes
import mmap
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import torch
from loguru import logger

from lightx2v.models.networks.magi2.checkpoint_io import _OFFICIAL_EP_SHARD_SUFFIXES, is_official_fp32_key


@lru_cache(maxsize=1)
def _musart():
    try:
        return ctypes.CDLL("libmusart.so")
    except OSError:
        return None


class _PinnedMapping(mmap.mmap):
    """Keep the page lock alive through torch.frombuffer's storage reference."""

    _runtime = None
    _pointer = None

    def register(self, ptr: int) -> bool:
        lib = _musart()
        if lib is None:
            return False
        pointer = ctypes.c_void_p(ptr)
        if lib.musaHostRegister(pointer, ctypes.c_size_t(len(self)), 0):
            lib.musaGetLastError()
            return False
        self._runtime = lib
        self._pointer = pointer
        return True

    def __del__(self) -> None:
        if self._pointer is not None:
            if self._runtime.musaHostUnregister(self._pointer):
                self._runtime.musaGetLastError()


def _empty_host(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """Allocate exactly the required bytes, avoiding pinned allocator size-class rounding."""
    nbytes = torch.Size(shape).numel() * dtype.itemsize
    if not nbytes:
        return torch.empty(shape, dtype=dtype, device="cpu")
    mapping = _PinnedMapping(-1, nbytes, flags=mmap.MAP_PRIVATE)
    flat = torch.frombuffer(mapping, dtype=torch.uint8)
    if mapping.register(flat.data_ptr()):
        return flat.view(dtype).view(shape)
    del flat, mapping
    try:
        return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
    except RuntimeError:
        logger.warning(f"[magi2] host registration failed, using pageable memory for {nbytes / 2**30:.2f} GiB")
        return torch.empty(shape, dtype=dtype, device="cpu")


def _parallel_copy_(dst: torch.Tensor, src: torch.Tensor, pool: ThreadPoolExecutor, workers: int) -> None:
    """Split large host copies across disjoint rows when OMP_NUM_THREADS=1."""
    if workers <= 1 or dst.nbytes < (32 << 20) or dst.ndim == 0 or dst.size(0) < 4:
        dst.copy_(src)
        return
    step = (dst.size(0) + workers - 1) // workers

    # Worker threads do not inherit the caller's inference mode. Their writes must
    # also be legal for buffers allocated inside torch.inference_mode().
    @torch.inference_mode()
    def copy_rows(start: int) -> None:
        dst[start : start + step].copy_(src[start : start + step])

    list(pool.map(copy_rows, range(0, dst.size(0), step)))


def pin_encoder_weight(encoder, weight):
    try:
        return weight.pin_memory()
    except RuntimeError:
        logger.warning("[magi2] Qwen pin_memory failed; keeping remaining encoder layers pageable")
        encoder.pin_cpu_weights = False
        return weight


def validate_fp8_weights(tensors):
    """Check pairs before either tensor is popped, split by modality or interleaved."""
    for name, weight in tensors.items():
        if name.endswith("_scale"):
            if name.removesuffix("_scale") not in tensors:
                raise ValueError(f"Orphan FP8 scale {name}")
            continue
        # Direct weight dictionaries can already have separate modality gates.
        if is_official_fp32_key(name) or ".attention.linear_g." in name:
            continue
        if weight.dtype != torch.float8_e4m3fn or weight.ndim not in (2, 3):
            raise ValueError(f"{name} requires offline E4M3 weights, got {weight.dtype} {tuple(weight.shape)}")
        scale = tensors.get(name + "_scale")
        expected = (*weight.shape[:-1], 1)
        if scale is None or scale.dtype != torch.float32 or scale.shape != expected:
            raise ValueError(f"{name}_scale requires FP32 per-channel scales with shape {expected}")


def get_host_pinner(config):
    """Keep non-expert weights pageable in hybrid mode. The offload manager stages them on demand."""
    hybrid = config.get("hybrid_host_offload") or os.environ.get("MAGI2_HYBRID_HOST") == "1"
    if not hybrid and os.environ.get("MAGI2_EXACT_PIN", "1") != "1":
        return None
    workers = int(config.get("load_workers", 8))

    def pin_host_unit(unit, pool):
        for name, tensor in unit.items():
            if hybrid and not name.removesuffix("_scale").endswith(_OFFICIAL_EP_SHARD_SUFFIXES):
                continue
            host = _empty_host(tensor.shape, tensor.dtype)
            _parallel_copy_(host, tensor, pool, workers)
            unit[name] = host

    return pin_host_unit
