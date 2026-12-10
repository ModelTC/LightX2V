# SPDX-License-Identifier: Apache-2.0
"""Shared residency, stage offload, and 2-family async block offload for MAGI-2 DiTs."""

from __future__ import annotations

from abc import abstractmethod

import torch
import torch.distributed as dist
from loguru import logger
from torch import nn

from lightx2v.common.offload.event_manager import EventSlotWeightAsyncStreamManager
from lightx2v.common.offload.module_adapter import (
    ModuleCPUWeights,
    NativeModuleBlockSlot,
    NativeModuleBlockSource,
    assign_module_tensor,
    module_tensors,
)
from lightx2v.common.transformer_infer.transformer_infer import BaseTransformerInfer
from lightx2v.models.networks.magi2.kernels import clear_magi2_runtime_caches
from lightx2v_platform.base.global_var import AI_DEVICE

torch_device_module = getattr(torch, AI_DEVICE)


class _FamilyBlockPool:
    """Two-slot async CPU->GPU prefetch pool for blocks sharing one architecture schema."""

    def __init__(
        self,
        *,
        name: str,
        indices: list[int],
        blocks: nn.ModuleList,
        device: torch.device,
        load_stream,
        compute_stream,
    ) -> None:
        self.name = name
        self.indices = list(indices)
        self.device = device
        sample_block = blocks[self.indices[0]]
        self.slots = [NativeModuleBlockSlot(sample_block, device) for _ in range(2)]
        self.sources = {idx: NativeModuleBlockSource(blocks[idx]) for idx in self.indices}
        self.manager = EventSlotWeightAsyncStreamManager(
            "block",
            load_stream=load_stream,
            compute_stream=compute_stream,
        )
        self.manager.init_cuda_buffer(blocks_cuda_buffer=self.slots)

    def reset(self) -> None:
        self.manager.reset_slots()


class _TwoFamilyBlockRunner:
    """Schedule interleaved block families (e.g. dense mm_layers + MoE/plain) without stream stalls."""

    def __init__(
        self,
        *,
        blocks: nn.ModuleList,
        mm_indices: set[int],
        device: torch.device,
        resident_indices: frozenset[int] = frozenset(),
    ) -> None:
        self.blocks = blocks
        self.num_blocks = len(blocks)
        self.resident_indices = frozenset(resident_indices)
        self.load_stream = torch_device_module.Stream(device=device)
        self.compute_stream = torch_device_module.default_stream(device=device)
        self.block_to_pool: dict[int, _FamilyBlockPool] = {}
        self.pools: list[_FamilyBlockPool] = []

        mm_list = sorted(i for i in range(self.num_blocks) if i in mm_indices and i not in self.resident_indices)
        main_list = sorted(i for i in range(self.num_blocks) if i not in mm_indices and i not in self.resident_indices)

        if mm_list:
            pool_mm = _FamilyBlockPool(
                name="mm",
                indices=mm_list,
                blocks=blocks,
                device=device,
                load_stream=self.load_stream,
                compute_stream=self.compute_stream,
            )
            self.pools.append(pool_mm)
            for idx in mm_list:
                self.block_to_pool[idx] = pool_mm

        if main_list:
            pool_main = _FamilyBlockPool(
                name="main",
                indices=main_list,
                blocks=blocks,
                device=device,
                load_stream=self.load_stream,
                compute_stream=self.compute_stream,
            )
            self.pools.append(pool_main)
            for idx in main_list:
                self.block_to_pool[idx] = pool_main

    def reset(self) -> None:
        self.compute_stream.synchronize()
        self.load_stream.synchronize()
        for pool in self.pools:
            pool.reset()

    def run(self, state: torch.Tensor, step_fn) -> torch.Tensor:
        if not self.pools:
            for block_idx in range(self.num_blocks):
                state = step_fn(block_idx, self.blocks[block_idx], state)
            return state

        caller = torch_device_module.current_stream(self.load_stream.device)
        self.load_stream.wait_stream(caller)

        assigned: dict[int, tuple[_FamilyBlockPool, int]] = {}
        cursors: dict[_FamilyBlockPool, int] = {}
        for pool in self.pools:
            count = min(2, len(pool.indices))
            for slot_idx in range(count):
                block_idx = pool.indices[slot_idx]
                pool.manager.prefetch_to_slot(slot_idx, block_idx, pool.sources)
                assigned[block_idx] = (pool, slot_idx)
            cursors[pool] = count

        try:
            for block_idx in range(self.num_blocks):
                if block_idx in self.resident_indices:
                    state = step_fn(block_idx, self.blocks[block_idx], state)
                    continue
                pool, slot_idx = assigned.pop(block_idx)
                slot = pool.manager.wait_ready(slot_idx, stream=caller)
                state = step_fn(block_idx, slot.module, state)
                pool.manager.record_free(slot_idx, stream=caller)

                next_pos = cursors[pool]
                if next_pos < len(pool.indices):
                    next_block_idx = pool.indices[next_pos]
                    cursors[pool] = next_pos + 1
                    pool.manager.prefetch_to_slot(slot_idx, next_block_idx, pool.sources)
                    assigned[next_block_idx] = (pool, slot_idx)

            return state
        except BaseException:
            caller.synchronize()
            self.load_stream.synchronize()
            self.reset()
            raise


class _PinnedStageSlab:
    """Packs selected frozen tensors into one contiguous pinned CPU slab for fast single-DMA stage swaps."""

    _ALIGN = 256

    def __init__(
        self,
        module: nn.Module,
        *,
        names: tuple[str, ...] | list[str] | None,
        device: torch.device,
        initially_on_cpu: bool,
    ) -> None:
        self.device = device
        tensors = module_tensors(module)
        selected = list(tensors) if names is None else [n for n in names if n in tensors]
        self.specs: list[tuple[str, int, int, torch.Size, torch.dtype]] = []
        offset = 0
        for name in selected:
            t = tensors[name]
            nbytes = t.numel() * t.element_size()
            offset = (offset + self._ALIGN - 1) & ~(self._ALIGN - 1)
            self.specs.append((name, offset, nbytes, t.shape, t.dtype))
            offset += nbytes
        self.total_bytes = max(offset, 1)

        self.cpu_slab = torch.empty((self.total_bytes,), dtype=torch.uint8, device="cpu", pin_memory=True)
        self.cpu_views: dict[str, torch.Tensor] = {}
        for name, off, nbytes, shape, dtype in self.specs:
            src = tensors[name].contiguous()
            cpu_view = self.cpu_slab[off : off + nbytes].view(dtype).view(shape)
            if initially_on_cpu:
                cpu_view.copy_(src, non_blocking=False)
                assign_module_tensor(module, name, cpu_view)
            else:
                # GPU->pinned host DtoH before releasing GPU storage
                cpu_view.copy_(src, non_blocking=False)
            self.cpu_views[name] = cpu_view
        self.gpu_slab: torch.Tensor | None = None
        if not initially_on_cpu:
            # First call happens during offload_to_cpu; immediately swap to CPU views.
            self._bind_cpu_views(module)

    def _bind_cpu_views(self, module: nn.Module) -> None:
        for name, view in self.cpu_views.items():
            assign_module_tensor(module, name, view)
        self.gpu_slab = None

    def load_to_device(self, module: nn.Module) -> None:
        if self.gpu_slab is not None:
            return
        gpu_slab = torch.empty((self.total_bytes,), dtype=torch.uint8, device=self.device)
        gpu_slab.copy_(self.cpu_slab, non_blocking=True)
        for name, off, nbytes, shape, dtype in self.specs:
            gpu_view = gpu_slab[off : off + nbytes].view(dtype).view(shape)
            assign_module_tensor(module, name, gpu_view)
        self.gpu_slab = gpu_slab
        torch_device_module.synchronize(self.device)

    def offload_to_cpu(self, module: nn.Module) -> None:
        if self.gpu_slab is None:
            return
        torch_device_module.synchronize(self.device)
        self._bind_cpu_views(module)
        torch_device_module.empty_cache()


class Magi2DiTBase(nn.Module, BaseTransformerInfer):
    """Base DiT supporting resident GPU, single-slab stage offload, and async block offload."""

    pre_adapter: nn.Module
    blocks: nn.ModuleList
    post_adapter: nn.Module

    def init_residency(
        self,
        *,
        config: dict,
        arch_config,
        device: torch.device,
        sp_group: dist.ProcessGroup | None,
        initially_on_cpu: bool,
        stage_offload_names: tuple[str, ...] | list[str] | None = None,
        resident_block_indices: frozenset[int] = frozenset(),
        adapters_on_device: bool = False,
    ) -> None:
        self.config = config
        self.arch_config = arch_config
        self.device = device
        self.sp_group = sp_group
        self.cpu_offload = bool(config.get("cpu_offload", False))
        self.offload_granularity = config.get("offload_granularity", "model") if self.cpu_offload else "resident"
        if self.cpu_offload and self.offload_granularity not in ("model", "block"):
            raise ValueError(f"Unsupported MAGI-2 offload_granularity={self.offload_granularity!r}; expected 'model' or 'block'")

        self.init_compile(config)
        self._mm_indices = frozenset(arch_config.mm_layers)
        self._compiled_mm_fn = None
        self._compiled_main_fn = None
        self._cpu_weights: ModuleCPUWeights | None = None
        self._stage_slab: _PinnedStageSlab | None = None
        self._stage_offload_names = tuple(stage_offload_names) if stage_offload_names is not None else None
        self._block_runner: _TwoFamilyBlockRunner | None = None
        self._adapter_prefixes = ("pre_adapter", "post_adapter")
        self._resident_block_indices = frozenset(resident_block_indices)
        self._adapters_on_device = adapters_on_device
        self._on_gpu = not initially_on_cpu

        if initially_on_cpu:
            if self.cpu_offload:
                if self.offload_granularity == "block" and (self._adapters_on_device or self._resident_block_indices):
                    if not self._adapters_on_device:
                        raise ValueError("Hybrid block residency requires adapters_on_device=True")
                    if len(self._resident_block_indices) < len(self.blocks):
                        self._block_runner = _TwoFamilyBlockRunner(
                            blocks=self.blocks,
                            mm_indices=set(arch_config.mm_layers),
                            device=device,
                            resident_indices=self._resident_block_indices,
                        )
                else:
                    self._cpu_weights = ModuleCPUWeights(self)
                    if self.offload_granularity == "block":
                        self._block_runner = _TwoFamilyBlockRunner(
                            blocks=self.blocks,
                            mm_indices=set(arch_config.mm_layers),
                            device=device,
                        )
            else:
                self._stage_slab = _PinnedStageSlab(
                    self,
                    names=self._stage_offload_names,
                    device=device,
                    initially_on_cpu=True,
                )

    def _invalidate_module_caches(self) -> None:
        clear_magi2_runtime_caches()

    def _ensure_cpu_shadow(self) -> ModuleCPUWeights:
        if self._cpu_weights is not None:
            return self._cpu_weights
        torch_device_module.synchronize(self.device)
        # Snapshot immutable GPU parameters into pinned host tensors once; future offloads reuse them cleanly.
        for name, tensor in module_tensors(self).items():
            host = torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=True)
            host.copy_(tensor, non_blocking=False)
            assign_module_tensor(self, name, host)
        self._invalidate_module_caches()
        self._cpu_weights = ModuleCPUWeights(self)
        self._on_gpu = False
        torch_device_module.empty_cache()
        return self._cpu_weights

    def load_to_device(self, prefixes: tuple[str, ...] | None = None) -> None:
        if self._on_gpu and prefixes is None:
            return
        if not self.cpu_offload and self._stage_slab is not None and prefixes is None:
            self._stage_slab.load_to_device(self)
            self._invalidate_module_caches()
            self._on_gpu = True
            return
        if self._cpu_weights is None:
            self.to(self.device)
            self._invalidate_module_caches()
            self._on_gpu = True
            return
        all_prefixes = prefixes or tuple(name for name, _ in self.named_children())
        self._cpu_weights.activate(all_prefixes, self.device)
        self._invalidate_module_caches()
        if prefixes is None:
            self._on_gpu = True

    def offload_to_cpu(self) -> None:
        if not self._on_gpu and (self._cpu_weights is not None or self._stage_slab is not None):
            return
        torch_device_module.synchronize(self.device)
        if not self.cpu_offload:
            if self._stage_slab is None:
                self._stage_slab = _PinnedStageSlab(
                    self,
                    names=self._stage_offload_names,
                    device=self.device,
                    initially_on_cpu=False,
                )
            else:
                self._stage_slab.offload_to_cpu(self)
            self._invalidate_module_caches()
            self._on_gpu = False
            torch_device_module.empty_cache()
            return
        if self._cpu_weights is None:
            self._ensure_cpu_shadow()
            return
        self._cpu_weights.restore()
        self._invalidate_module_caches()
        self._on_gpu = False
        torch_device_module.empty_cache()

    def _compile_family_fn(self, fn):
        if self.compile_backend == "default":
            options = {"options": self.compile_options} if self.compile_options else {}
            return torch.compile(fn, dynamic=True, **options)
        return torch.compile(fn, dynamic=True, backend=self._compile_backend_obj)

    def run_block(self, block_idx: int, block: nn.Module, *args):
        if not self.use_compile:
            return self.infer_block(block, *args)
        if block_idx in self._mm_indices:
            if self._compiled_mm_fn is None:
                self._compiled_mm_fn = self._compile_family_fn(self._infer_mm_block)
            return self._compiled_mm_fn(block, *args)
        if self._compiled_main_fn is None:
            self._compiled_main_fn = self._compile_family_fn(self._infer_main_block)
        return self._compiled_main_fn(block, *args)

    def close(self) -> None:
        if self._block_runner is not None:
            self._block_runner.reset()
        self._stage_slab = None
        self._compiled_mm_fn = None
        self._compiled_main_fn = None
        self.compiled_blocks.clear()

    def infer(self):
        raise NotImplementedError("Call Magi2DiTBase.forward(...) directly")

    @abstractmethod
    def infer_block(self, block: nn.Module, state: torch.Tensor, *args) -> torch.Tensor:
        raise NotImplementedError

    def _infer_mm_block(self, block: nn.Module, *args):
        return self.infer_block(block, *args)

    def _infer_main_block(self, block: nn.Module, *args):
        return self.infer_block(block, *args)

    def _run_blocks(self, state: torch.Tensor, step_args: tuple) -> torch.Tensor:
        if self._block_runner is not None:

            def step(block_idx: int, slot_module: nn.Module, cur: torch.Tensor) -> torch.Tensor:
                return self.run_block(block_idx, slot_module, cur, *step_args)

            return self._block_runner.run(state, step)

        for block_idx, block in enumerate(self.blocks):
            state = self.run_block(block_idx, block, state, *step_args)
        return state

    def _run_with_residency(self, fn):
        if self.cpu_offload and self.offload_granularity == "block":
            if self._adapters_on_device:
                return fn()
            assert self._cpu_weights is not None
            self._cpu_weights.activate(self._adapter_prefixes, self.device)
            try:
                return fn()
            finally:
                torch_device_module.synchronize(self.device)
                self._cpu_weights.restore()
                self._invalidate_module_caches()
                torch_device_module.empty_cache()

        if self.cpu_offload and self.offload_granularity == "model":
            self.load_to_device()
            try:
                return fn()
            finally:
                self.offload_to_cpu()

        if not self._on_gpu:
            self.load_to_device()
        return fn()

    @staticmethod
    def _log_param_summary(name: str, model: nn.Module) -> None:
        gpu_bytes = 0
        cpu_bytes = 0
        for t in module_tensors(model).values():
            nbytes = t.numel() * t.element_size()
            if t.device.type == "cpu":
                cpu_bytes += nbytes
            else:
                gpu_bytes += nbytes
        total_bytes = gpu_bytes + cpu_bytes
        if gpu_bytes and cpu_bytes:
            logger.info(
                f"[magi2] loaded {name}: {total_bytes / (1024**3):.2f} GiB "
                f"(gpu={gpu_bytes / (1024**3):.2f} GiB, cpu={cpu_bytes / (1024**3):.2f} GiB)"
            )
        else:
            logger.info(f"[magi2] loaded {name}: {total_bytes / (1024**3):.2f} GiB")
