# SPDX-License-Identifier: Apache-2.0
"""Host storage and offline FP8 checkpoint loading for MAGI-2 on MUSA."""

from __future__ import annotations

import ctypes
import mmap
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import lru_cache

import torch
from loguru import logger
from safetensors import safe_open

from lightx2v.models.networks.magi2.checkpoint_io import _OFFICIAL_EP_SHARD_SUFFIXES, _UnpinnedCPUWeightMap, is_official_fp32_key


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


class MusaWeightLoader:
    """Each stream owns its mappings, so reopening a replaced shard reads the new file."""

    def __init__(self, config: dict, *, pin_cpu: bool) -> None:
        self.fp8 = config.get("dit_quant_scheme") == "fp8-triton"
        self._host_views: dict[str, torch.Tensor] = {}
        self.hybrid = pin_cpu and (config.get("hybrid_host_offload") or os.environ.get("MAGI2_HYBRID_HOST") == "1")
        self.exact_pin = self.hybrid or (pin_cpu and os.environ.get("MAGI2_EXACT_PIN", "1") == "1")
        self.workers = int(config.get("load_workers", 8))
        self._files: dict[str, safe_open] | None = {} if self.hybrid or not pin_cpu else None

    def validate(self, weight_map):
        if self.fp8 != any(name.endswith("_scale") for name in weight_map):
            raise ValueError("MAGI-2 checkpoint scales do not match the configured DiT precision. FP8 requires prequantized weights.")

    def open_shard(self, path, *, framework):
        if self._files is None:
            return safe_open(path, framework=framework)
        # One reader per path and stream. Keep the mapping across units without
        # materializing views for every tensor in the file.
        if path not in self._files:
            self._files[path] = safe_open(path, framework=framework, device="cpu")
        return nullcontext(self._files[path])

    def prepare_unit(self, raw, unit, unit_device, pool):
        """Keep per-channel weights and scales in the same row order through Gate/Up interleaving."""
        if self.fp8:
            validate_fp8_weights(raw)
        if unit_device.type != "cpu":
            # Run the shared gate/up permutation on the resident device.
            for name, tensor in raw.items():
                raw[name] = tensor.to(unit_device)
            return
        if not self.exact_pin:
            return
        for name in list(raw):
            weight_key = name.removesuffix("_scale")
            if weight_key.endswith(".moe_mlp.experts.w13_weight"):
                unit[name] = self.pin(raw.pop(name), pool, interleave=True)
                self._host_views[name] = unit[name]
            elif self.hybrid and not weight_key.endswith(_OFFICIAL_EP_SHARD_SUFFIXES):
                self._host_views[name] = raw[name]

    def prepare_host_unit(self, unit, pool):
        if not self.exact_pin:
            return unit
        # Interleaving and dtype casts replace views, so compare identity, not keys.
        for name, tensor in unit.items():
            if self._host_views.get(name) is not tensor:
                unit[name] = self.pin(tensor, pool)
        self._host_views.clear()
        return _UnpinnedCPUWeightMap(unit)

    def pin(self, tensor: torch.Tensor, pool: ThreadPoolExecutor, *, interleave: bool = False) -> torch.Tensor:
        """Copy to page-locked storage, optionally interleaving expert gate/up in one pass."""
        out = _empty_host(tensor.shape, tensor.dtype)
        if interleave:
            experts, rows, width = tensor.shape
            src = tensor.view(experts, 2, rows // 2, width).transpose(1, 2)
            _parallel_copy_(out.view_as(src), src, pool, self.workers)
        else:
            _parallel_copy_(out, tensor, pool, self.workers)
        return out
