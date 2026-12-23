"""Model-independent planning and loading for an immutable offload group."""

from dataclasses import dataclass, replace

import torch

from lightx2v.common.offload.block_layout import ALIGNMENT_BYTES, BlockBuffer, BlockLayout, BlockLoadContext, TensorSpec
from lightx2v.common.offload.shared_weight_map import PinnedWeightViewMap, is_store_tensor
from lightx2v.utils.envs import GET_DTYPE, GET_SENSITIVE_DTYPE
from lightx2v_platform.base.global_var import AI_DEVICE
from lightx2v_platform.ops.offload import get_block_offload_backend
from lightx2v_platform.ops.offload.weight_storage import StorageDescription, TensorMetadata


@dataclass
class OffloadGroup:
    blocks: object
    device_slots: object
    checkpoint_prefixes: tuple[str, ...]

    def __post_init__(self):
        if not self.blocks or len(self.device_slots) != 2 or len(self.blocks) != len(self.checkpoint_prefixes):
            raise ValueError("An offload group requires CPU blocks, their checkpoint prefixes, and two device slots")
        if any(not prefix or not prefix.endswith(".") for prefix in self.checkpoint_prefixes):
            raise ValueError("Block checkpoint prefixes must be nonempty and end with '.'")


def validate_contiguous_config(config, lora_path=None, *, allow_parallel=False, allow_compile=False):
    if "cpu_offload_layout" in config:
        raise ValueError("Replace cpu_offload_layout with cpu_offload_block_contiguous: per_tensor -> false, contiguous -> true")
    contiguous = config.get("cpu_offload_block_contiguous", False)
    if type(contiguous) is not bool:
        raise ValueError("cpu_offload_block_contiguous must be a boolean")
    if not contiguous:
        return
    get_block_offload_backend()
    if not config.get("cpu_offload", False) or config.get("offload_granularity", "block") != "block":
        raise ValueError("contiguous layout requires CPU block offload")
    if bool(config.get("dit_quantized")) != (config.get("dit_quant_scheme", "Default") != "Default"):
        raise ValueError("dit_quantized must agree with dit_quant_scheme")
    incompatible = [
        "shared_cpu_weights",
        "lazy_load",
        "tensor_parallel",
        "pipefusion_parallel",
        "lora_configs",
        "lora_path",
        "enable_cuda_graph",
        "dummy_model",
        "do_mm_calib",
        "weight_auto_quant",
        "quant_method",
        "adapter_model_path",
    ]
    if not allow_parallel:
        incompatible.extend(("parallel", "seq_parallel", "cfg_parallel"))
    if not allow_compile:
        incompatible.append("use_compile")
    if config.get("lora_mode", "merge") in ("separate", "consumer") or any(config.get(key) for key in incompatible) or lora_path or config.get("feature_caching", "NoCaching") != "NoCaching":
        raise ValueError("contiguous layout requires static rank-local weights, single-device eager inference, and NoCaching")
    if GET_SENSITIVE_DTYPE() != GET_DTYPE():
        raise ValueError("contiguous layout requires the default sensitive-layer dtype")
    if not allow_parallel and torch.distributed.is_initialized() and torch.distributed.get_world_size() != 1:
        raise ValueError("contiguous layout currently supports a single rank")


def _describe(leaf, metadata, path):
    if getattr(leaf, "is_post_adapter", False):
        raise ValueError(f"contiguous layout does not support adapter blocks: {path}")
    describe = getattr(leaf, "describe_storage", None)
    if describe is not None:
        return describe(metadata)
    # Stateless computation operators expose an empty state_dict before loading.
    state_dict = getattr(leaf, "state_dict", None)
    if state_dict is not None:
        try:
            if not state_dict():
                return StorageDescription()
        except AttributeError:
            pass
    raise ValueError(f"Missing storage contract: {path} ({type(leaf).__name__})")


def _shared_block_storage(entries, sources):
    """Adopt a pre-packed shared arena slice when all block tensors live contiguously."""
    if not isinstance(sources, PinnedWeightViewMap):
        return None
    arenas = getattr(getattr(sources, "owner", None), "arenas", None)
    if not arenas:
        return None
    arena_by_shmid = {arena.shmid: arena for arena in arenas}

    placed = []
    block_arena = None
    for key, name, shape, dtype, transpose in entries:
        tensor = sources[name]
        if not is_store_tensor(tensor) or not tensor.is_pinned() or not tensor.is_contiguous():
            raise ValueError(f"Contiguous cpu_weight_store requires pinned contiguous tensor: {name}")
        shmid = tensor.untyped_storage()._lightx2v_weight_store_shmid
        arena = arena_by_shmid.get(shmid)
        if arena is None:
            raise ValueError(f"Contiguous cpu_weight_store arena not found for tensor: {name}")
        if block_arena is None:
            block_arena = arena
        elif block_arena is not arena:
            raise ValueError(f"Contiguous cpu_weight_store block spans multiple arenas at {name}; preload with cpu_offload_block_contiguous=true")
        if tensor.dtype != dtype or tuple(tensor.shape) != tuple(shape):
            raise ValueError(f"Contiguous cpu_weight_store tensor mismatch for {name}: got {tuple(tensor.shape)} {tensor.dtype}, expected {tuple(shape)} {dtype}")
        arena_offset = tensor.data_ptr() - arena.address
        placed.append((arena_offset, key, name, tuple(shape), dtype, transpose))

    if not placed:
        raise ValueError("A contiguous block must contain weights")
    placed.sort(key=lambda item: item[0])
    block_base = placed[0][0]
    if block_base < 0 or block_base % ALIGNMENT_BYTES:
        raise ValueError(f"Contiguous cpu_weight_store block base offset {block_base} is not {ALIGNMENT_BYTES}-byte aligned")

    specs = []
    prev_end = 0
    for arena_offset, key, name, shape, dtype, transpose in placed:
        rel_offset = arena_offset - block_base
        if rel_offset < prev_end or rel_offset % ALIGNMENT_BYTES:
            raise ValueError(f"Contiguous cpu_weight_store tensor {name} has invalid relative offset {rel_offset}")
        spec = TensorSpec(key, name, shape, dtype, transpose, rel_offset)
        specs.append(spec)
        prev_end = rel_offset + spec.nbytes

    if block_base + prev_end > block_arena.raw.numel():
        raise ValueError("Contiguous cpu_weight_store block exceeds its arena")
    layout = BlockLayout(tuple(specs), prev_end)
    return layout, block_arena.raw.narrow(0, block_base, prev_end)


def _match_slot_layout(entries, target_layout):
    by_key = {}
    for key, name, shape, dtype, transpose in entries:
        if key in by_key:
            raise ValueError(f"Duplicate device slot entry: {name}")
        by_key[key] = (name, tuple(torch.Size(shape)), dtype, transpose)
    if by_key.keys() != {spec.key for spec in target_layout.tensors}:
        raise ValueError("Device slot operators do not match shared CPU block layout")
    specs = []
    for spec in target_layout.tensors:
        name, shape, dtype, transpose = by_key[spec.key]
        if (shape, dtype, transpose) != (spec.shape, spec.dtype, spec.transpose):
            raise ValueError(f"Device slot tensor mismatch for {name}: {(shape, dtype, transpose)} != {(spec.shape, spec.dtype, spec.transpose)}")
        specs.append(TensorSpec(spec.key, name, shape, dtype, transpose, spec.offset))
    return BlockLayout(tuple(specs), target_layout.nbytes)


class BlockLoadPlan:
    def __init__(self, block, metadata, source_names, prefix=None, device_buffer=False, sources=None, layout=None):
        self.operators = dict(block.named_weight_leaves())
        self.auxiliary = {}
        entries = []
        for path, leaf in self.operators.items():
            description = _describe(leaf, metadata, path)
            if description.tensors and bool(leaf.create_cuda_buffer) != device_buffer:
                raise ValueError(f"Block storage role disagrees with operator buffers: {path}")
            for spec in description.tensors:
                entries.append(((path, spec.attr), spec.name, spec.shape, spec.dtype, spec.transpose))
            for attr, name in description.auxiliary:
                self.auxiliary[path, attr] = name
        self._shared_storage = None
        if not device_buffer and sources is not None and (shared := _shared_block_storage(entries, sources)) is not None:
            self.layout, self._shared_storage = shared
        elif device_buffer and layout is not None:
            self.layout = _match_slot_layout(entries, layout)
        else:
            self.layout = BlockLayout.build(entries)
        names = {spec.name for spec in self.layout.tensors}
        if prefix is not None:
            scoped = {name for name in source_names if name.startswith(prefix)}
            if names != scoped:
                raise ValueError(f"Unmapped or out-of-scope block weights for {prefix}: {sorted(names ^ scoped)}")
        self.device = torch.device(AI_DEVICE if device_buffer else "cpu")
        self.device_buffer = device_buffer

    def load(self, block, sources):
        if self._shared_storage is not None:
            buffer = BlockBuffer(self.layout, self._shared_storage)
            self._shared_storage = None
        else:
            backend = get_block_offload_backend()
            buffer = BlockBuffer.allocate(self.layout, self.device, backend=backend)
        context = BlockLoadContext(sources, buffer)
        for leaf in self.operators.values():
            if hasattr(leaf, "bind_storage"):
                leaf.bind_storage(context)
            elif hasattr(leaf, "load"):
                leaf.load(context)
        context.finish()
        for spec in self.layout.tensors:
            path, attr = spec.key
            leaf = self.operators[path]
            actual = getattr(leaf, f"{attr}_cuda_buffer" if self.device_buffer else f"pin_{attr}")
            expected = buffer.view(spec, operator=True)
            if (actual.data_ptr(), actual.dtype, actual.shape, actual.stride(), actual.device) != (expected.data_ptr(), expected.dtype, expected.shape, expected.stride(), expected.device):
                raise ValueError(f"Contiguous weight escaped its planned view: {spec.name}")
            if self.device.type == "cpu" and not actual.is_pinned():
                raise ValueError(f"Contiguous weight is not pinned: {spec.name}")
            if self.device_buffer:
                setattr(leaf, attr, actual)
        names = {spec.name for spec in self.layout.tensors} | set(self.auxiliary.values())
        extra = {name for name, tensor in block.state_dict().items() if tensor is not None} - names
        if extra:
            raise ValueError(f"Undeclared contiguous block state: {sorted(extra)}")
        block.block_buffer = buffer
        block.block_auxiliary = {(path, attr): getattr(self.operators[path], attr) for path, attr in self.auxiliary}
        block._block_load_plan = None


def prepare_contiguous_group(group, sources, metadata=None):
    """Plan every member before loaders can consume any checkpoint tensors."""
    get_block_offload_backend().prepare()
    if group is None:
        raise ValueError("The model has not declared a block offload group")
    if metadata is None:
        metadata = {name: TensorMetadata(tuple(tensor.shape), tensor.dtype) for name, tensor in sources.items()}
    else:
        metadata = {name: replace(metadata[name], loaded_dtype=tensor.dtype) for name, tensor in sources.items()}
    plans, owned = [], set()
    for block, prefix in zip(group.blocks, group.checkpoint_prefixes):
        plan = BlockLoadPlan(block, metadata, sources.keys(), prefix, sources=sources)
        names = {spec.name for spec in plan.layout.tensors}
        if names & owned:
            raise ValueError(f"Overlapping offload block ownership: {sorted(names & owned)}")
        owned.update(names)
        plans.append((block, plan))
    cpu_layout = plans[0][1].layout
    for slot in group.device_slots:
        plans.append((slot, BlockLoadPlan(slot, metadata, sources.keys(), device_buffer=True, layout=cpu_layout)))
    if any(plan.layout != cpu_layout for _, plan in plans):
        raise ValueError("CPU blocks and device slots must have matching layouts within an offload group")
    for name in owned:
        if sources[name].device.type != "cpu":
            raise ValueError(f"Expected a CPU checkpoint tensor: {name}")
        if tuple(sources[name].shape) != metadata[name].shape:
            raise ValueError(f"Checkpoint shape changed before block loading: {name}")
    for block, plan in plans:
        block._block_load_plan = plan


def validate_group_checkpoints(group, metadata):
    """Validate original dtypes even when the ordinary loader already cast them."""
    for block in group.blocks:
        for _, leaf in block.named_weight_leaves():
            validate = getattr(leaf, "validate_checkpoint", None)
            if validate is not None:
                validate(metadata)
