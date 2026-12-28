# SPDX-License-Identifier: Apache-2.0
"""MUSA host storage and online FP8 conversion for official MAGI-2 checkpoints."""

from __future__ import annotations

import ctypes
import mmap
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import safetensors.torch
import torch
from loguru import logger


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


class MusaWeightLoader:
    """Each stream owns its mappings, so reopening a replaced shard reads the new file."""

    def __init__(self, *, pin_cpu: bool, hybrid_host_offload: bool, workers: int) -> None:
        self.hybrid = pin_cpu and (hybrid_host_offload or os.environ.get("MAGI2_HYBRID_HOST") == "1")
        self.exact_pin = self.hybrid or (pin_cpu and os.environ.get("MAGI2_EXACT_PIN", "1") == "1")
        self.use_mmap = self.hybrid or not pin_cpu
        self.workers = workers
        self._files: dict[str, dict[str, torch.Tensor]] = {}

    def mapped_shard(self, path: str) -> dict[str, torch.Tensor]:
        # The streaming loop submits at most one job per path and joins all
        # shard reads before advancing to the next unit.
        if path not in self._files:
            self._files[path] = safetensors.torch.load_file(path, device="cpu")
        return self._files[path]

    def pin(self, tensor: torch.Tensor, pool: ThreadPoolExecutor, *, interleave: bool = False, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Copy to page-locked storage, optionally interleaving expert gate/up in one pass."""
        out = _empty_host(tensor.shape, dtype or tensor.dtype)
        if interleave:
            experts, rows, width = tensor.shape
            src = tensor.view(experts, 2, rows // 2, width).transpose(1, 2)
            _parallel_copy_(out.view_as(src), src, pool, self.workers)
        else:
            _parallel_copy_(out, tensor, pool, self.workers)
        return out


def quantize_experts(tensor: torch.Tensor, device: torch.device, *, interleave: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert a local EP slice in chunks, interleaving W13 before computing block scales."""
    from lightx2v_platform.ops.magi2.mthreads_musa.kernels import quantize_weight_fp8_128x128

    experts, rows, width = tensor.shape
    q = torch.empty(tensor.shape, dtype=torch.float8_e4m3fn, device=device)
    scales = torch.empty((experts, rows // 128, width // 128), dtype=torch.float32, device=device)
    for start in range(0, experts, 128):
        chunk = tensor[start : start + 128].to(device)
        if interleave:
            chunk = chunk.view(-1, 2, rows // 2, width).transpose(1, 2).reshape_as(chunk)
        q[start : start + 128], scales[start : start + 128] = quantize_weight_fp8_128x128(chunk)
        del chunk
    return q, scales


def quantize_weight(name: str, tensor: torch.Tensor, device: torch.device, *, num_modality: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Only original BF16 tensors can be safely interleaved and quantized online."""
    from lightx2v_platform.ops.magi2.mthreads_musa.kernels import quantize_weight_fp8_128x128

    if tensor.dtype != torch.bfloat16 or tensor.ndim not in (2, 3) or tensor.shape[-2] % 128 or tensor.shape[-1] % 128:
        raise ValueError(f"fp8-mate requires BF16 weights with 128-aligned dimensions, got {name} {tensor.dtype} {tuple(tensor.shape)}")
    if tensor.ndim == 3:
        return quantize_experts(tensor, device, interleave=name.endswith(".moe_mlp.experts.w13_weight"))

    tensor = tensor.to(device)
    if name.endswith((".mlp.up_gate_proj.weight", ".mlp.shared_expert_fc1.weight", ".mlp.modality_specific_shared_expert_fc1.weight")):
        rows, width = tensor.shape
        tensor = tensor.view(num_modality, 2, -1, width).transpose(1, 2).reshape(rows, width)
    return quantize_weight_fp8_128x128(tensor)
