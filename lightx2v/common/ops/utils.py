import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from loguru import logger
from safetensors import safe_open

from lightx2v.common.offload.block_layout import BlockLoadContext
from lightx2v.common.offload.shared_weight_map import consume_weight, is_store_tensor
from lightx2v.utils.envs import *
from lightx2v_platform.base.global_var import AI_DEVICE
from lightx2v_platform.ops.offload import copy_to_cpu, get_transposed_weight_copy


def resolve_block_name(name, block_index, adapter_block_index=None, is_post_adapter=False):
    """Resolve the name according to the block index, replacing the block index in the name with the specified block_index.

    Args:
        name: Original tensor name, e.g. "blocks.0.weight"
        block_index: Target block index
        adapter_block_index: Target adapter block index (optional)
        is_post_adapter: Whether to perform post-adapter block index replacement (optional)

    Returns:
        Resolved name, e.g. "blocks.1.weight" (when block_index=1)

    Example:
        >>> self._resolve_block_name("blocks.0.weight", 1)
        "blocks.1.weight"
    """
    if is_post_adapter:
        return re.sub(r"\.\d+", lambda m: f".{adapter_block_index}", name, count=1)
    else:
        return re.sub(r"\.\d+", lambda m: f".{block_index}", name, count=1)


def get_source_tensor(source_name, weight_dict, lazy_load, lazy_load_file, use_infer_dtype, scale_force_fp32, bias_force_fp32, *, dtype=None):
    """Get the source tensor from either weight dictionary or lazy loading safetensors file.

    Args:
        source_name: Name of the target tensor to get
        weight_dict: Preloaded weight dictionary
        lazy_load: Whether to enable lazy loading mode
        lazy_load_file: File or directory path for lazy loading
        use_infer_dtype: Whether to convert tensor to inference dtype
        scale_force_fp32: Whether to force weight_scale tensors to float32
        bias_force_fp32: Whether to force bias tensors to float32
        dtype: Explicit output dtype, overriding the global inference dtype when supplied

    Returns:
        The target tensor retrieved from the source with appropriate dtype conversion applied
    """
    if lazy_load:
        if Path(lazy_load_file).is_file():
            lazy_load_file_path = lazy_load_file
        else:
            lazy_load_file_path = os.path.join(
                lazy_load_file,
                f"block_{source_name.split('.')[1]}.safetensors",
            )
        with safe_open(lazy_load_file_path, framework="pt", device="cpu") as lazy_load_file:
            tensor = lazy_load_file.get_tensor(source_name)
    else:
        tensor = weight_dict[source_name]

    if dtype is not None:
        return tensor.to(dtype)
    if use_infer_dtype:
        return tensor.to(GET_DTYPE())
    if (scale_force_fp32 and "weight_scale" in source_name) or (bias_force_fp32 and "bias" in source_name):
        return tensor.to(torch.float32)
    return tensor


def create_pin_tensor(tensor, transpose=False, dtype=None):
    """Create a tensor with pinned memory for faster data transfer to GPU.

    Args:
        tensor: Source tensor to be converted to pinned memory
        transpose: Whether to transpose the tensor after creating pinned memory (optional)
        dtype: Target data type of the pinned tensor (optional, defaults to source tensor's dtype)

    Returns:
        Pinned memory tensor (on CPU) with optional transposition applied.
        Falls back to regular CPU tensor if pinned memory allocation fails.
    """
    dtype = dtype or tensor.dtype
    try:
        pin_tensor = torch.empty(tensor.shape, pin_memory=True, dtype=dtype)
    except Exception as e:
        logger.warning(f"Failed to allocate pinned memory (shape={tensor.shape}, dtype={dtype}): {e}. Falling back to regular CPU memory.")
        pin_tensor = torch.empty(tensor.shape, dtype=dtype)
    pin_tensor = pin_tensor.copy_(tensor)
    if transpose:
        pin_tensor = pin_tensor.t()
    del tensor
    return pin_tensor


def get_lazy_load_file_path(lazy_load_file, weight_name_for_block=None):
    """Get the full file path for lazy loading, handling both file and directory inputs.

    Args:
        lazy_load_file: Base file or directory path for lazy loading
        weight_name_for_block: Tensor weight name to generate block-specific file path (optional)

    Returns:
        Resolved full file path for lazy loading
    """
    if weight_name_for_block is None:
        return lazy_load_file
    if Path(lazy_load_file).is_file():
        return lazy_load_file
    else:
        return os.path.join(
            lazy_load_file,
            f"block_{weight_name_for_block.split('.')[1]}.safetensors",
        )


def create_cuda_buffers(base_attrs, weight_dict, lazy_load, lazy_load_file, use_infer_dtype=None, scale_force_fp32=False, bias_force_fp32=False, *, dtype=None):
    """Create tensor buffers and move them to CUDA device (specified by AI_DEVICE).

    Args:
        base_attrs: [(name, attr_name, transpose), ...] List of tensor loading specifications,
                    where transpose indicates whether transposition is required
        weight_dict: Preloaded weight dictionary
        lazy_load: Whether to use lazy loading mode
        lazy_load_file: File or directory path for lazy loading
        use_infer_dtype: Whether to convert tensors to inference dtype (optional)
        scale_force_fp32: Whether to force weight_scale tensors to float32 (optional)
        bias_force_fp32: Whether to force bias tensors to float32 (optional)
        dtype: Explicit output dtype, overriding the global inference dtype when supplied

    Returns:
        dict: {attr_name: tensor, ...} Dictionary of tensors located on CUDA device
    """
    if isinstance(weight_dict, BlockLoadContext):
        return {attr: weight_dict.take(name, transpose) for name, attr, transpose in base_attrs}
    result = {}
    for name, attr_name, transpose in base_attrs:
        tensor = get_source_tensor(name, weight_dict, lazy_load, lazy_load_file, use_infer_dtype, scale_force_fp32, bias_force_fp32, dtype=dtype)
        if transpose:
            tensor = tensor.t()
        result[attr_name] = tensor.to(AI_DEVICE)

    return result


def create_cpu_buffers(base_attrs, lazy_load_file, use_infer_dtype=False, scale_force_fp32=False, bias_force_fp32=False, *, dtype=None):
    """Create pinned memory tensor buffers on CPU for lazy loading scenario.

    Args:
        base_attrs: [(name, attr_name, transpose), ...] Configuration list,
                    where transpose indicates whether transposition is required
        lazy_load_file: File or directory path for lazy loading
        use_infer_dtype: Whether to convert tensors to inference dtype (optional)
        scale_force_fp32: Whether to force weight_scale tensors to float32 (optional)
        bias_force_fp32: Whether to force bias tensors to float32 (optional)
        dtype: Explicit output dtype, overriding the global inference dtype when supplied

    Returns:
        dict: {attr_name: tensor, ...} Dictionary of pinned memory tensors on CPU
    """
    result = {}

    # Use get_source_tensor to load the tensor (weight_dict is not required when lazy_load=True)
    for name, attr_name, transpose in base_attrs:
        tensor = get_source_tensor(
            name, {}, lazy_load=True, lazy_load_file=lazy_load_file, use_infer_dtype=use_infer_dtype, scale_force_fp32=scale_force_fp32, bias_force_fp32=bias_force_fp32, dtype=dtype
        )
        result[attr_name] = create_pin_tensor(tensor, transpose=transpose)

    return result


def create_default_tensors(base_attrs, weight_dict):
    """Create default tensors (device tensors and pinned memory tensors) based on the source weight device.

    Args:
        base_attrs: [(name, attr_name, transpose), ...] Configuration list,
                    where transpose indicates whether transposition is required
        weight_dict: Preloaded weight dictionary

    Returns:
        tuple: (device_tensors_dict, pin_tensors_dict)
        device_tensors_dict: {attr_name: tensor, ...} Tensors located on the original weight device
        pin_tensors_dict: {attr_name: tensor, ...} Tensors with pinned memory on CPU
    """
    if isinstance(weight_dict, BlockLoadContext):
        return {}, {attr: weight_dict.take(name, transpose) for name, attr, transpose in base_attrs}
    device_tensors = {}
    pin_tensors = {}

    if not base_attrs:
        return device_tensors, pin_tensors

    first_tensor_name = base_attrs[0][0]
    device = weight_dict[first_tensor_name].device

    if device.type == "cpu":
        for name, attr_name, transpose in base_attrs:
            if name in weight_dict:
                tensor, is_shared = consume_weight(weight_dict, name)
                if is_shared:
                    pin_tensors[attr_name] = tensor.t() if transpose else tensor
                else:
                    pin_tensors[attr_name] = create_pin_tensor(tensor, transpose=transpose)
    else:
        for name, attr_name, transpose in base_attrs:
            if name in weight_dict:
                tensor = weight_dict[name]
                if transpose:
                    tensor = tensor.t()
                device_tensors[attr_name] = tensor

    return device_tensors, pin_tensors


def move_tensor_to_device(obj, attr_name, target_device, non_blocking=False, use_copy=False):
    """Move an optional weight, copying back to its pinned storage when use_copy is set."""
    pin_tensor = getattr(obj, f"pin_{attr_name}", None)
    tensor = getattr(obj, attr_name, None)
    if pin_tensor is not None:
        if use_copy and tensor is not None and not is_store_tensor(pin_tensor):
            tensor = copy_to_cpu(pin_tensor, tensor, non_blocking=non_blocking)
            setattr(obj, attr_name, tensor.to(target_device))
        else:
            setattr(obj, attr_name, pin_tensor.to(target_device, non_blocking=non_blocking))
    elif tensor is not None:
        setattr(obj, attr_name, tensor.to(target_device, non_blocking=non_blocking))


def _is_transposed_cpu_view(tensor):
    return isinstance(tensor, torch.Tensor) and tensor.device.type == "cpu" and tensor.dim() == 2 and not tensor.is_contiguous() and tensor.t().is_contiguous()


def move_transposed_weight_module_to_device(module, non_blocking=True):
    """Move a weight module with an optional platform transposed-copy override."""
    copy_transposed = get_transposed_weight_copy()
    if copy_transposed is None:
        module.to_cuda(non_blocking=non_blocking)
        return False

    base_attrs = getattr(module, "base_attrs", ())
    transposed_attrs = {attr_name for _, attr_name, transpose in base_attrs if transpose and _is_transposed_cpu_view(getattr(module, f"pin_{attr_name}", None))}
    if not transposed_attrs:
        module.to_cuda(non_blocking=non_blocking)
        return False

    for _, attr_name, _ in base_attrs:
        if attr_name in transposed_attrs:
            pin_tensor = getattr(module, f"pin_{attr_name}")
            setattr(
                module,
                attr_name,
                copy_transposed(pin_tensor, AI_DEVICE, non_blocking=non_blocking),
            )
        else:
            move_tensor_to_device(module, attr_name, AI_DEVICE, non_blocking=non_blocking)

    for lora_attr in getattr(module, "lora_attrs", {}):
        value = getattr(module, lora_attr, None)
        if isinstance(value, torch.Tensor):
            setattr(module, lora_attr, value.to(AI_DEVICE, non_blocking=non_blocking))
    return True


def build_lora_and_diff_names(weight_name, lora_prefix):
    """Build the full names of LoRA (down/up/alpha) and weight difference tensors.

    Args:
        weight_name: Original weight tensor name
        lora_prefix: Prefix string for LoRA tensor names; None preserves the full weight name

    Returns:
        tuple: (lora_down_name, lora_up_name, lora_alpha_name, weight_diff_name, bias_diff_name)
        Full names of various LoRA and difference tensors
    """
    base_name = weight_name[:-7]
    parts = base_name.split(".")
    relative_path = ".".join(parts[1:])
    lora_base = base_name if lora_prefix is None else f"{lora_prefix}.{relative_path}"
    lora_down_name = f"{lora_base}.lora_down.weight"
    lora_up_name = f"{lora_base}.lora_up.weight"
    lora_alpha_name = f"{lora_base}.alpha"
    weight_diff_name = f"{lora_base}.diff"
    bias_diff_name = f"{lora_base}.diff_b"
    return lora_down_name, lora_up_name, lora_alpha_name, weight_diff_name, bias_diff_name


def move_attr_to_cuda(cls, base_attrs, lora_attrs, non_blocking=False):
    """Move base attributes and LoRA attributes to CUDA device.

    Args:
        cls: Target class instance containing tensor attributes
        base_attrs: [(name, attr_name, transpose), ...] List of base attribute specifications
        lora_attrs: Dictionary mapping LoRA attribute names to their name attributes
        non_blocking: Whether to perform non-blocking data transfer (optional)
    """
    # Base
    for _, base_attr_name, _ in base_attrs:
        move_tensor_to_device(cls, base_attr_name, AI_DEVICE, non_blocking)
    # Lora
    for lora_attr, _ in lora_attrs.items():
        if hasattr(cls, lora_attr) and getattr(cls, lora_attr) is not None:
            setattr(cls, lora_attr, getattr(cls, lora_attr).to(AI_DEVICE, non_blocking=non_blocking))


def move_attr_to_cpu(cls, base_attrs, lora_attrs, non_blocking=False):
    """Move base attributes and LoRA attributes to CPU device.

    Args:
        cls: Target class instance containing tensor attributes
        base_attrs: [(name, attr_name, transpose), ...] List of base attribute specifications
        lora_attrs: Dictionary mapping LoRA attribute names to their name attributes
        non_blocking: Whether to perform non-blocking data transfer (optional)
    """
    # Base
    for _, base_attr_name, _ in base_attrs:
        move_tensor_to_device(cls, base_attr_name, "cpu", non_blocking, use_copy=True)
    # Lora
    for lora_attr, _ in lora_attrs.items():
        if hasattr(cls, lora_attr) and getattr(cls, lora_attr) is not None:
            setattr(cls, lora_attr, getattr(cls, lora_attr).to("cpu", non_blocking=non_blocking))


def state_dict(cls, base_attrs, lora_attrs, destination=None):
    """Generate state dictionary containing base attributes and LoRA attributes.

    Args:
        cls: Target class instance containing tensor attributes
        base_attrs: [(name, attr_name, transpose), ...] List of base attribute specifications
        lora_attrs: Dictionary mapping LoRA attribute names to their name attributes
        destination: Optional destination dictionary to store state dict (if None, creates new dict)

    Returns:
        dict: State dictionary containing all base and LoRA attributes with their corresponding names
    """
    if destination is None:
        destination = {}
    # Base
    for _, base_attr, _ in base_attrs:
        pin_base_attr = getattr(cls, f"pin_{base_attr}", None)
        device_attr = getattr(cls, base_attr, None)
        name_attr = f"{base_attr}_name" if hasattr(cls, f"{base_attr}_name") else None
        if name_attr:
            name = getattr(cls, name_attr)
            destination[name] = pin_base_attr if pin_base_attr is not None else device_attr
    # Lora
    for lora_attr, name_attr in lora_attrs.items():
        if hasattr(cls, lora_attr):
            destination[getattr(cls, name_attr)] = getattr(cls, lora_attr)
    return destination


def load_state_dict(cls, base_attrs, lora_attrs, destination, block_index, adapter_block_index=None):
    """Load state dictionary into class instance, resolving block indices for base and LoRA attributes.

    Args:
        cls: Target class instance to load state dict into
        base_attrs: [(name, attr_name, transpose), ...] List of base attribute specifications
        lora_attrs: Dictionary mapping LoRA attribute names to their name attributes
        destination: Source state dictionary to load from
        block_index: Block index to resolve tensor names
        adapter_block_index: Adapter block index for post-adapter scenarios (optional)
    """
    # Base
    for name, attr_name, _ in base_attrs:
        actual_name = resolve_block_name(name, block_index, adapter_block_index, cls.is_post_adapter)
        cuda_buffer_attr = f"{attr_name}_cuda_buffer"
        if actual_name in destination:
            if hasattr(cls, cuda_buffer_attr):
                setattr(cls, attr_name, copy_weight_h2d(getattr(cls, cuda_buffer_attr), destination[actual_name]))
        else:
            setattr(cls, attr_name, None)
    # Lora
    for lora_attr, lora_attr_name in lora_attrs.items():
        name = resolve_block_name(getattr(cls, lora_attr_name), block_index)
        if name in destination:
            setattr(cls, lora_attr, getattr(cls, lora_attr).copy_(destination[name], non_blocking=True).to(AI_DEVICE))


# Pageable-source H2D bounce: a non-pinned CPU weight (shared mmap view) copied with
# copy_(non_blocking=True) makes the MUSA runtime cache a private pinned staging copy per
# tensor (~28 GiB per rank per step on the 20s clip). Route such sources through a
# per-destination-buffer reusable pinned staging tensor + completion event so double-buffered
# offload slots overlap H2D with compute without stalling the host thread, and copy transposed
# 2D views in their contiguous underlying layout to avoid slow CPU 2D transposes.
_PAGEABLE_BOUNCE: dict = {}
_BOUNCE_COPY_POOL: ThreadPoolExecutor | None = None
_PIN_BOUNCE_DISABLED: bool = False


def clear_pageable_bounce_cache() -> None:
    """Release cached host bounce buffers (e.g. when unloading an offloaded model)."""
    global _PIN_BOUNCE_DISABLED
    _PAGEABLE_BOUNCE.clear()
    _PIN_BOUNCE_DISABLED = False


def _host_mem_available_gib() -> float | None:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024 * 1024)
    except OSError:
        return None
    return None


def _copy_cpu_bounce_(dst: torch.Tensor, src: torch.Tensor) -> None:
    """Copy a large contiguous CPU weight into its pinned bounce buffer using a small thread pool."""
    global _BOUNCE_COPY_POOL
    if dst.dim() >= 1 and dst.shape[0] >= 4 and dst.numel() * dst.element_size() >= (16 << 20):
        workers = int(os.environ.get("LIGHTX2V_BOUNCE_COPY_THREADS", "4"))
        if workers > 1:
            if _BOUNCE_COPY_POOL is None:
                _BOUNCE_COPY_POOL = ThreadPoolExecutor(max_workers=workers)
            step = (dst.shape[0] + workers - 1) // workers
            ranges = [(s, min(s + step, dst.shape[0])) for s in range(0, dst.shape[0], step)]

            def _slice(r: tuple[int, int]) -> None:
                s, e = r
                dst[s:e].copy_(src[s:e])

            list(_BOUNCE_COPY_POOL.map(_slice, ranges))
            return
    dst.copy_(src)


def _is_2d_transposed_contiguous(tensor: torch.Tensor) -> bool:
    return tensor.dim() == 2 and not tensor.is_contiguous() and tensor.t().is_contiguous()


def copy_weight_h2d(cuda_buf, src):
    if _is_2d_transposed_contiguous(cuda_buf) and _is_2d_transposed_contiguous(src):
        dst_view = cuda_buf.t()
        src_view = src.t()
    else:
        dst_view = cuda_buf
        src_view = src

    if dst_view.device.type == "cpu":
        dst_view.copy_(src_view)
        return cuda_buf
    if dst_view.device.type == "supa":
        dst_view.copy_(src_view, non_blocking=False)
        return cuda_buf

    try:
        pageable = src_view.device.type == "cpu" and not src_view.is_pinned()
    except (RuntimeError, AttributeError):
        pageable = False
    if not pageable:
        dst_view.copy_(src_view, non_blocking=True)
        return cuda_buf

    global _PIN_BOUNCE_DISABLED
    async_bounce = os.environ.get("LIGHTX2V_ASYNC_PAGEABLE_BOUNCE", "1") != "0"
    if async_bounce and not _PIN_BOUNCE_DISABLED:
        # Guard against exhausting the node's pinned/cgroup memory budget on very tight
        # long-clip offload configurations (e.g. 30s with >700 GiB already page-locked).
        min_headroom = float(os.environ.get("LIGHTX2V_ASYNC_BOUNCE_MIN_AVAIL_GIB", "80.0"))
        avail_gib = _host_mem_available_gib()
        if avail_gib is not None and avail_gib < min_headroom:
            _PIN_BOUNCE_DISABLED = True

    if async_bounce and not _PIN_BOUNCE_DISABLED:
        key = ("async", dst_view.data_ptr(), src_view.dtype, tuple(src_view.shape))
        entry = _PAGEABLE_BOUNCE.get(key)
        if entry is None:
            try:
                buf = torch.empty(src_view.shape, dtype=src_view.dtype, pin_memory=True)
                dev_mod = getattr(torch, AI_DEVICE)
                ev = dev_mod.Event()
                entry = [buf, ev, False]
                _PAGEABLE_BOUNCE[key] = entry
            except RuntimeError:
                # Node hit the driver pinned-total ceiling: disable per-slot pinned bounce
                # for the rest of this model lifecycle and fall back to compact (dtype, shape) reuse.
                _PIN_BOUNCE_DISABLED = True
                entry = None
        if entry is not None:
            buf, ev, ev_recorded = entry
            if ev_recorded:
                ev.synchronize()
            _copy_cpu_bounce_(buf, src_view)
            dst_view.copy_(buf, non_blocking=True)
            dev_mod = getattr(torch, AI_DEVICE)
            ev.record(dev_mod.current_stream(dst_view.device))
            entry[2] = True
            return cuda_buf

    key = (src_view.dtype, tuple(src_view.shape))
    buf = _PAGEABLE_BOUNCE.get(key)
    if buf is None:
        if _PIN_BOUNCE_DISABLED:
            buf = torch.empty(src_view.shape, dtype=src_view.dtype)
        else:
            try:
                buf = torch.empty(src_view.shape, dtype=src_view.dtype, pin_memory=True)
            except RuntimeError:
                _PIN_BOUNCE_DISABLED = True
                buf = torch.empty(src_view.shape, dtype=src_view.dtype)
        _PAGEABLE_BOUNCE[key] = buf
    _copy_cpu_bounce_(buf, src_view)
    dst_view.copy_(buf, non_blocking=False)
    return cuda_buf
