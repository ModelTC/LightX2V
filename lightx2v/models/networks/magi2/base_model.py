# SPDX-License-Identifier: Apache-2.0
"""LightX2V BaseTransformerModel base class for official MAGI-2, Preview, and Refiner DiTs."""

from __future__ import annotations

import gc
from contextlib import nullcontext
from typing import Any

import torch
import torch.distributed as dist
from loguru import logger

from lightx2v.common.modules.weight_module import WeightModule
from lightx2v.common.offload.resident import uniform_resident_indices
from lightx2v.common.ops.utils import create_pin_tensor
from lightx2v.models.networks.base_model import BaseTransformerModel
from lightx2v.models.networks.magi2.checkpoint_io import (
    Magi2ExpertShard,
    stream_magi2_units,
)
from lightx2v.models.networks.magi2.kernels import clear_magi2_runtime_caches
from lightx2v.models.networks.magi2.weights.common import expand_modality_weights
from lightx2v.utils.memory import maybe_empty_cache
from lightx2v_platform.base.global_var import AI_DEVICE

torch_device_module = getattr(torch, AI_DEVICE)


def _leaf_gpu_and_cpu_tensors(leaf) -> list[tuple[str, torch.Tensor | None, torch.Tensor | None]]:
    """Return (attr_name, device_tensor, pin_tensor) tuples for a LightX2V WeightModule leaf."""
    if hasattr(leaf, "base_attrs"):
        return [(attr_name, getattr(leaf, attr_name, None), getattr(leaf, f"pin_{attr_name}", None)) for _, attr_name, _ in leaf.base_attrs]
    if hasattr(leaf, "tensor_name"):
        return [("tensor", getattr(leaf, "tensor", None), getattr(leaf, "pin_tensor", None))]
    return []


def _move_weight_module_to_device(root: WeightModule, device: torch.device, *, non_blocking: bool = False) -> None:
    for _, leaf in root.named_weight_leaves():
        for attr_name, dev_t, pin_t in _leaf_gpu_and_cpu_tensors(leaf):
            if dev_t is not None and dev_t.device == device:
                continue
            if pin_t is not None:
                setattr(leaf, attr_name, pin_t.to(device, non_blocking=non_blocking))
            elif dev_t is not None:
                setattr(leaf, attr_name, dev_t.to(device, non_blocking=non_blocking))
        for lora_attr in getattr(leaf, "lora_attrs", {}):
            val = getattr(leaf, lora_attr, None)
            if isinstance(val, torch.Tensor) and val.device != device:
                setattr(leaf, lora_attr, val.to(device, non_blocking=non_blocking))


def _offload_weight_module_to_cpu(root: WeightModule, *, pin_memory: bool = True) -> None:
    """Offload immutable inference WeightModule tensors to CPU (instant free if CPU copy already exists)."""
    for _, leaf in root.named_weight_leaves():
        for attr_name, dev_t, pin_t in _leaf_gpu_and_cpu_tensors(leaf):
            if pin_t is None and dev_t is not None:
                if dev_t.device.type != "cpu":
                    cpu_t = dev_t.to("cpu")
                else:
                    cpu_t = dev_t
                if pin_memory and not cpu_t.is_pinned():
                    if cpu_t.dim() == 2 and not cpu_t.is_contiguous() and cpu_t.t().is_contiguous():
                        pin_t = create_pin_tensor(cpu_t.t().contiguous(), transpose=True)
                    else:
                        pin_t = create_pin_tensor(cpu_t.contiguous(), transpose=False)
                else:
                    pin_t = cpu_t
                setattr(leaf, f"pin_{attr_name}", pin_t)
            if dev_t is not None:
                setattr(leaf, attr_name, None)
        for lora_attr in getattr(leaf, "lora_attrs", {}):
            val = getattr(leaf, lora_attr, None)
            if isinstance(val, torch.Tensor) and val.device.type != "cpu":
                setattr(leaf, lora_attr, val.to("cpu"))


def _shard_block_dense_weights(block: WeightModule, sp_rank: int, sp_size: int) -> int:
    """Shard 2D non-FP32 Dense MMWeight tensors along dim 0 across sp_group, freeing (sp_size-1)/sp_size VRAM."""
    saved_bytes = 0
    for _, leaf in block.named_weight_leaves():
        if not hasattr(leaf, "base_attrs"):
            continue
        w = getattr(leaf, "weight", None)
        if w is None or w.device.type == "cpu" or w.ndim != 2 or w.dtype == torch.float32:
            continue
        if w.shape[0] % sp_size != 0:
            continue
        full_shape = tuple(w.shape)
        full_nbytes = w.numel() * w.element_size()
        # Use .clone() (not .contiguous()) so the 1/sp_size shard owns a fresh storage and frees the full weight.
        shard = w.chunk(sp_size, dim=0)[sp_rank].clone()
        leaf._dense_shard = shard
        leaf._dense_shard_full_shape = full_shape
        leaf._dense_shard_dtype = w.dtype
        leaf.weight = shard
        del w
        saved_bytes += full_nbytes - shard.numel() * shard.element_size()
    return saved_bytes


def _validate_weight_module_loaded(name: str, roots: tuple[WeightModule, ...]) -> tuple[int, int]:
    """Verify all WeightModule leaves are populated and return (gpu_bytes, cpu_bytes)."""
    gpu_bytes = 0
    cpu_bytes = 0
    missing: list[str] = []
    for root in roots:
        for leaf_path, leaf in root.named_weight_leaves():
            for attr_name, dev_t, pin_t in _leaf_gpu_and_cpu_tensors(leaf):
                if dev_t is None and pin_t is None:
                    missing.append(f"{leaf_path}.{attr_name}")
                    continue
                if dev_t is not None:
                    nbytes = dev_t.numel() * dev_t.element_size()
                    if dev_t.device.type == "cpu":
                        cpu_bytes += nbytes
                    else:
                        gpu_bytes += nbytes
                if pin_t is not None:
                    cpu_bytes += pin_t.numel() * pin_t.element_size()
    if missing:
        raise ValueError(f"{name}: {len(missing)} WeightModule leaf tensor(s) not loaded, first: {missing[:8]}")
    return gpu_bytes, cpu_bytes


class Magi2BaseModel(BaseTransformerModel):
    """LightX2V BaseTransformerModel base class shared by Magi2Model, Magi2PreviewModel, and Magi2RefinerModel."""

    _loader_mode: str = "official"
    _model_label: str = "magi2"

    def __init__(
        self,
        model_path: str,
        config: dict,
        device: torch.device,
        *,
        arch_config: Any = None,
        param_dtype: torch.dtype = torch.bfloat16,
        sp_group: dist.ProcessGroup | None = None,
        ep_group: dist.ProcessGroup | None = None,
        initially_on_cpu: bool | None = None,
        lora_path: str | None = None,
        lora_strength: float = 1.0,
        weight_dict: dict[str, torch.Tensor] | None = None,
    ) -> None:
        super().__init__(model_path, config, device, model_type=None, lora_path=lora_path, lora_strength=lora_strength)
        self.param_dtype = param_dtype
        self.sp_group = sp_group if sp_group is not None else self.seq_p_group
        self.ep_group = ep_group
        self.arch_config = arch_config or self._resolve_arch_config(model_path, config)
        if weight_dict is None:
            self._check_arch_config(self.arch_config, model_path)

        self.shard = self._build_expert_shard()
        self.pin_cpu_weights = bool(config.get("pin_cpu_weights", True))
        self.cpu_offload_block_contiguous = bool(config.get("cpu_offload_block_contiguous", False))
        self.dense_weight_sharding = bool(config.get("dense_weight_sharding", False) and self.sp_group is not None and dist.get_world_size(self.sp_group) > 1)
        self.dense_shard_async = bool(config.get("dense_shard_async", False))
        self.dense_shard_group: dist.ProcessGroup | None = None
        if self.dense_weight_sharding:
            if self.dense_shard_async:
                ranks = dist.get_process_group_ranks(self.sp_group)
                self.dense_shard_group = dist.new_group(ranks=ranks)
            else:
                self.dense_shard_group = self.sp_group
        self.resident_block_indices: frozenset[int] = frozenset()
        self.adapters_on_device: bool = False
        self._on_gpu: bool = False
        self.transformer_infer = None
        self._plan_residency(initially_on_cpu=initially_on_cpu)

        self._init_infer_class()
        self._init_weights(weight_dict=weight_dict)
        self._init_infer()

    def _validate_contiguous_config(self, lora_path) -> None:
        from lightx2v.common.offload.block_loader import validate_contiguous_config

        validate_contiguous_config(
            self.config,
            lora_path,
            allow_parallel=True,
            allow_compile=True,
        )
        if self.config.get("cpu_offload_block_contiguous", False):
            if not self.config.get("pin_cpu_weights", True):
                raise ValueError("MAGI-2 contiguous block offload requires pin_cpu_weights=True")
            if self.config.get("dit_quantized", False):
                raise ValueError("MAGI-2 contiguous block offload does not support dit_quantized")

    def _device_ctx(self):
        if self.device.type == AI_DEVICE:
            return torch_device_module.device(self.device)
        return nullcontext()

    def _resolve_arch_config(self, model_path: str, config: dict):
        raise NotImplementedError

    def _check_arch_config(self, arch_config, model_path: str) -> None:
        raise NotImplementedError

    def _build_expert_shard(self) -> Magi2ExpertShard:
        return Magi2ExpertShard.from_group(
            ep_group=self.ep_group,
            num_heads=self.arch_config.moe_num_heads,
            num_experts=self.arch_config.moe_num_experts,
        )

    def _plan_residency(self, *, initially_on_cpu: bool | None) -> None:
        block_offload = self.cpu_offload and self.offload_granularity == "block"
        if block_offload:
            pre_post = self.config.get("pre_post_resident", True)
            first_block = self.config.get("first_block_resident", True)
            if not isinstance(pre_post, bool) or not isinstance(first_block, bool):
                raise ValueError("pre_post_resident and first_block_resident must be booleans")
            self.adapters_on_device = pre_post
            if "resident_blocks" in self.config:
                spec = self.config["resident_blocks"]
                if isinstance(spec, (list, tuple)):
                    indices = {int(i) for i in spec}
                else:
                    indices = set(range(int(spec)))
                if not all(0 <= i < self.arch_config.num_layers for i in indices):
                    raise ValueError(f"resident_blocks indices must be in [0, {self.arch_config.num_layers})")
                self.resident_block_indices = frozenset(indices)
            else:
                count = self.config.get("offload_resident_blocks", int(first_block))
                # Keeping the entire multimodal family saves both of its staging slots.
                arch = self.arch_config
                if arch.mm_layers and count >= len(arch.mm_layers):
                    main = [i for i in range(arch.num_layers) if i not in arch.mm_layers]
                    selected = uniform_resident_indices(len(main), count - len(arch.mm_layers))
                    self.resident_block_indices = frozenset(arch.mm_layers).union(main[i] for i in selected)
                else:
                    self.resident_block_indices = frozenset(uniform_resident_indices(arch.num_layers, count))
            logger.info(f"[magi2] {self._model_label} block offload: pre/post resident={pre_post}, resident blocks={sorted(self.resident_block_indices)}")
        elif not self.cpu_offload:
            self.resident_block_indices = frozenset(range(self.arch_config.num_layers))
            self.adapters_on_device = True
        else:
            self.resident_block_indices = frozenset()
            self.adapters_on_device = False

        if initially_on_cpu is None:
            if self.cpu_offload:
                all_resident = self.adapters_on_device and len(self.resident_block_indices) == self.arch_config.num_layers
                self._initially_on_cpu = not all_resident
            else:
                self._initially_on_cpu = False
        else:
            self._initially_on_cpu = bool(initially_on_cpu)
            if self._initially_on_cpu and not block_offload:
                self.resident_block_indices = frozenset()
                self.adapters_on_device = False

        self._use_hybrid = block_offload and (self.adapters_on_device or bool(self.resident_block_indices))
        self._on_gpu = not self._initially_on_cpu

    def _build_weight_containers(self) -> None:
        self.pre_weight = self.pre_weight_class(self.config)
        self.transformer_weights = self.transformer_weight_class(
            self.config,
            self.arch_config,
            resident_block_indices=self.resident_block_indices,
        )
        self.post_weight = self.post_weight_class(self.config)

    def _init_weights_impl(self, weight_dict=None) -> None:
        self._build_weight_containers()

        if weight_dict is not None:
            self._load_from_weight_dict(weight_dict)
        else:
            self._load_from_checkpoint_streaming()

        if self.config.get("lora_mode", "merge") in ("separate", "consumer") and self.lora_path is not None:
            self._register_lora(self.lora_path, self.lora_strength)

        gpu_bytes, cpu_bytes = _validate_weight_module_loaded(
            self._model_label,
            (self.pre_weight, self.transformer_weights.blocks, self.post_weight),
        )
        total_bytes = gpu_bytes + cpu_bytes
        if gpu_bytes and cpu_bytes:
            logger.info(f"[magi2] loaded {self._model_label} (ep={self.shard.ep_size}): {total_bytes / (1024**3):.2f} GiB (gpu={gpu_bytes / (1024**3):.2f} GiB, cpu={cpu_bytes / (1024**3):.2f} GiB)")
        else:
            logger.info(f"[magi2] loaded {self._model_label} (ep={self.shard.ep_size}): {total_bytes / (1024**3):.2f} GiB")

        torch_device_module.empty_cache()
        gc.collect()

    def _load_from_weight_dict(self, weight_dict: dict[str, torch.Tensor]) -> None:
        expand_modality_weights(self.transformer_weights.blocks, weight_dict)
        if self.cpu_offload_block_contiguous:
            from lightx2v.common.offload.block_loader import prepare_contiguous_group

            if self.transformer_weights.offload_mm_group is not None:
                prepare_contiguous_group(self.transformer_weights.offload_mm_group, weight_dict)
            if self.transformer_weights.offload_main_group is not None:
                prepare_contiguous_group(self.transformer_weights.offload_main_group, weight_dict)

        # Load CUDA offload buffer templates BEFORE source blocks (CPU loading pops from weight_dict).
        with self._device_ctx():
            if self.transformer_weights.offload_mm_block_cuda_buffers is not None:
                self.transformer_weights.offload_mm_block_cuda_buffers.load(weight_dict)
            if self.transformer_weights.offload_main_block_cuda_buffers is not None:
                self.transformer_weights.offload_main_block_cuda_buffers.load(weight_dict)
        self.pre_weight.load(weight_dict)
        self.transformer_weights.blocks.load(weight_dict)
        self.post_weight.load(weight_dict)

        # Unlike streaming checkpoints, in-memory CPU weights are not placed per unit before loading.
        if self._use_hybrid:
            if self.adapters_on_device:
                _move_weight_module_to_device(self.pre_weight, self.device)
                _move_weight_module_to_device(self.post_weight, self.device)
            for idx in self.resident_block_indices:
                _move_weight_module_to_device(self.transformer_weights.blocks[idx], self.device)
        if self.dense_weight_sharding:
            sp_rank = dist.get_rank(self.sp_group)
            sp_size = dist.get_world_size(self.sp_group)
            for idx in sorted(self.resident_block_indices):
                _shard_block_dense_weights(self.transformer_weights.blocks[idx], sp_rank, sp_size)

    def _load_contiguous_streamed_block(
        self,
        block_idx: int,
        unit_dict: dict[str, torch.Tensor],
        *,
        family: str,
        template_idx: int,
        device_slots,
        family_layouts: dict[str, Any],
    ) -> None:
        from lightx2v.common.offload.block_loader import BlockLoadPlan
        from lightx2v_platform.ops.offload.weight_storage import TensorMetadata

        for name, tensor in unit_dict.items():
            if tensor.device.type != "cpu":
                raise ValueError(f"Expected a CPU checkpoint tensor for contiguous offload block: {name}")
        metadata = {name: TensorMetadata(tuple(t.shape), t.dtype, t.dtype) for name, t in unit_dict.items()}
        block = self.transformer_weights.blocks[block_idx]
        plan = BlockLoadPlan(block, metadata, unit_dict.keys(), prefix=f"blocks.{block_idx}.")

        if family not in family_layouts:
            if block_idx != template_idx:
                raise RuntimeError(f"Expected first streamed offloaded {family} block to be template blocks.{template_idx}, got blocks.{block_idx}")
            family_layouts[family] = plan.layout
            with self._device_ctx():
                for slot in device_slots:
                    slot_plan = BlockLoadPlan(slot, metadata, unit_dict.keys(), device_buffer=True, layout=plan.layout)
                    slot_plan.load(slot, unit_dict)
        elif plan.layout != family_layouts[family]:
            raise ValueError(f"Contiguous {family} block {block_idx} layout differs from template block {template_idx}")

        plan.load(block, unit_dict)

    def _load_from_checkpoint_streaming(self) -> None:
        load_device = self.device if (not self._initially_on_cpu or self._use_hybrid) else torch.device("cpu")
        mm_template = self.transformer_weights.mm_offload_indices[0] if self.transformer_weights.mm_offload_indices else None
        main_template = self.transformer_weights.main_offload_indices[0] if self.transformer_weights.main_offload_indices else None
        mm_offload_set = frozenset(self.transformer_weights.mm_offload_indices)
        main_offload_set = frozenset(self.transformer_weights.main_offload_indices)
        family_layouts: dict[str, Any] = {}

        if self.cpu_offload_block_contiguous and (mm_offload_set or main_offload_set):
            from lightx2v_platform.ops.offload import get_block_offload_backend

            get_block_offload_backend().prepare()

        fp8_blockwise = self.config.get("dit_quant_scheme") == "fp8-mate"
        biren_w8a16_moe = self.config.get("dit_quant_scheme") == "biren-w8a16-moe"
        dense_sharded_saved = 0
        sp_rank = dist.get_rank(self.sp_group) if self.dense_weight_sharding else 0
        sp_size = dist.get_world_size(self.sp_group) if self.dense_weight_sharding else 1

        for uname, unit_dict in stream_magi2_units(
            checkpoint_dir=self.model_path,
            mode=self._loader_mode,
            arch_config=self.arch_config,
            shard=self.shard,
            param_dtype=self.param_dtype,
            device=load_device,
            resident_block_indices=self.resident_block_indices if self._use_hybrid else None,
            adapters_on_device=self.adapters_on_device if self._use_hybrid else None,
            pin_cpu=self.pin_cpu_weights,
            pin_expert_down_blocks=self.config.get("pin_expert_down_blocks", 0),
            max_workers=int(self.config.get("load_workers", 8)),
            hybrid_host_offload=bool(self.config.get("hybrid_host_offload", False)),
            fp8_blockwise=fp8_blockwise,
            biren_w8a16_moe=biren_w8a16_moe,
        ):
            if uname == "pre_adapter":
                self.pre_weight.load(unit_dict)
            elif uname == "post_adapter":
                self.post_weight.load(unit_dict)
            elif uname.startswith("blocks."):
                block_idx = int(uname.split(".", 1)[1])
                expand_modality_weights(self.transformer_weights.blocks[block_idx], unit_dict)
                if self.cpu_offload_block_contiguous and block_idx in mm_offload_set:
                    self._load_contiguous_streamed_block(
                        block_idx,
                        unit_dict,
                        family="mm",
                        template_idx=mm_template,
                        device_slots=self.transformer_weights.offload_mm_block_cuda_buffers,
                        family_layouts=family_layouts,
                    )
                elif self.cpu_offload_block_contiguous and block_idx in main_offload_set:
                    self._load_contiguous_streamed_block(
                        block_idx,
                        unit_dict,
                        family="main",
                        template_idx=main_template,
                        device_slots=self.transformer_weights.offload_main_block_cuda_buffers,
                        family_layouts=family_layouts,
                    )
                else:
                    with self._device_ctx():
                        if block_idx == mm_template and self.transformer_weights.offload_mm_block_cuda_buffers is not None:
                            self.transformer_weights.offload_mm_block_cuda_buffers.load(unit_dict)
                        if block_idx == main_template and self.transformer_weights.offload_main_block_cuda_buffers is not None:
                            self.transformer_weights.offload_main_block_cuda_buffers.load(unit_dict)
                    self.transformer_weights.blocks[block_idx].load(unit_dict)
                    unit_dict.clear()
                    if self.dense_weight_sharding and block_idx in self.resident_block_indices:
                        dense_sharded_saved += _shard_block_dense_weights(self.transformer_weights.blocks[block_idx], sp_rank, sp_size)
            del unit_dict

        if self.dense_weight_sharding and dense_sharded_saved > 0:
            logger.info(f"[magi2] dense weight sharding across {sp_size} ranks saved {dense_sharded_saved / (1024**3):.2f} GiB/rank (async={self.dense_shard_async})")

        if self.cpu_offload_block_contiguous:
            if mm_offload_set and "mm" not in family_layouts:
                raise RuntimeError("Contiguous MM offload group was not populated from checkpoint")
            if main_offload_set and "main" not in family_layouts:
                raise RuntimeError("Contiguous Main offload group was not populated from checkpoint")

    def _init_offload_manager(self) -> None:
        self.transformer_infer.init_offload_managers(self.transformer_weights, self.device)
        if self.dense_weight_sharding:
            self.transformer_infer.init_dense_shard_manager(
                self.transformer_weights,
                self.device,
                gather_group=self.dense_shard_group,
                async_gather=self.dense_shard_async,
            )

    def set_scheduler(self, scheduler) -> None:
        self.scheduler = scheduler
        self.transformer_infer.set_scheduler(scheduler)

    def to_cuda(self) -> None:
        self.load_to_device()

    def to_cpu(self) -> None:
        self.offload_to_cpu()

    def load_to_device(self) -> None:
        if self.cpu_offload and self.offload_granularity == "block":
            return
        if self._on_gpu:
            return
        _move_weight_module_to_device(self.pre_weight, self.device, non_blocking=True)
        _move_weight_module_to_device(self.transformer_weights.blocks, self.device, non_blocking=True)
        _move_weight_module_to_device(self.post_weight, self.device, non_blocking=True)
        torch_device_module.synchronize(self.device)
        clear_magi2_runtime_caches()
        self._on_gpu = True

    def offload_to_cpu(self) -> None:
        if self.cpu_offload and self.offload_granularity == "block":
            return
        if not self._on_gpu:
            return
        torch_device_module.synchronize(self.device)
        _offload_weight_module_to_cpu(self.pre_weight, pin_memory=self.pin_cpu_weights)
        _offload_weight_module_to_cpu(self.transformer_weights.blocks, pin_memory=self.pin_cpu_weights)
        _offload_weight_module_to_cpu(self.post_weight, pin_memory=self.pin_cpu_weights)
        clear_magi2_runtime_caches()
        self._on_gpu = False
        torch_device_module.empty_cache()

    def _run_with_residency(self, fn):
        if self.cpu_offload and self.offload_granularity == "block":
            if self.adapters_on_device:
                return fn()
            _move_weight_module_to_device(self.pre_weight, self.device, non_blocking=True)
            _move_weight_module_to_device(self.post_weight, self.device, non_blocking=True)
            torch_device_module.synchronize(self.device)
            try:
                return fn()
            finally:
                torch_device_module.synchronize(self.device)
                _offload_weight_module_to_cpu(self.pre_weight, pin_memory=self.pin_cpu_weights)
                _offload_weight_module_to_cpu(self.post_weight, pin_memory=self.pin_cpu_weights)
                maybe_empty_cache(self.config)

        if self.cpu_offload and not self._on_gpu:
            self.load_to_device()
            try:
                return fn()
            finally:
                self.offload_to_cpu()
        return fn()

    def close(self) -> None:
        clear_magi2_runtime_caches()
        if self.transformer_infer is not None:
            self.transformer_infer.close()
        tw = getattr(self, "transformer_weights", None)
        if tw is not None:
            for attr in ("offload_mm_block_cuda_buffers", "offload_main_block_cuda_buffers"):
                if getattr(tw, attr, None) is not None:
                    setattr(tw, attr, None)
        for attr in ("transformer_weights", "pre_weight", "post_weight"):
            if hasattr(self, attr):
                setattr(self, attr, None)
        self.close_numa_cpu_weights()
        self.close_shared_cpu_weights()

    def _seq_parallel_pre_process(self, pre_infer_out):
        return pre_infer_out

    def _seq_parallel_post_process(self, output, pre_infer_out=None):
        del pre_infer_out
        return output

    @torch.no_grad()
    def _infer_cond_uncond(self, inputs, infer_condition=True):
        del infer_condition
        return self.infer(**inputs)

    def __call__(self, *args, **kwargs):
        return self.infer(*args, **kwargs)
