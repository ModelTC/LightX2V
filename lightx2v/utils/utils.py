from pathlib import Path

import safetensors
import torch
import torch.distributed as dist
from loguru import logger

from lightx2v.utils.parallel import sync_rank_errors
from lightx2v_platform.base.global_var import AI_DEVICE

torch_device_module = getattr(torch, AI_DEVICE)


def _read_weights(checkpoint_path, remove_key, include_keys):
    def selected(key):
        if include_keys:
            return any(part in key for part in include_keys)
        return not remove_key or remove_key not in key

    path = Path(checkpoint_path)
    logger.info(f"Loading weights from {path}")
    if path.suffix in (".pt", ".pth", ".tar"):
        weights = torch.load(path, map_location="cpu", weights_only=True)
        # Wan-Animate-2 training checkpoints also contain optimizer state.
        if isinstance(weights.get("model_state"), dict):
            weights = weights["model_state"]
        return {key: tensor for key, tensor in weights.items() if selected(key)}

    if path.is_dir():
        files = (file for file in path.iterdir() if file.name.endswith(".safetensors"))
    elif path.is_file():
        files = [path]
    else:
        raise ValueError(f"{path} does not exist")

    weights = {}
    for file in files:
        with safetensors.safe_open(file, framework="pt", device="cpu") as f:
            for key in f.keys():
                if selected(key):
                    weights[key] = f.get_tensor(key)
    return weights


def broadcast_weights(weights, cpu_offload):
    """Replicate rank 0 weights on each rank's local device or in CPU memory."""
    from lightx2v.utils.ggml_tensor import GGMLTensor

    source = dist.get_rank() == 0
    metadata = [None]
    if source:
        # Mixed GGUF tensors need their logical shape and format as well as the packed byte layout.
        layout = {}
        for key, weight in weights.items():
            if not isinstance(weight, (torch.Tensor, GGMLTensor)):
                layout = f"Expected tensor for {key}, got {type(weight).__name__}"
                break
            if weight.device.type == "meta":
                layout = f"Cannot broadcast meta tensor for {key}"
                break
            ggml = (weight.orig_shape, weight.gguf_type) if isinstance(weight, GGMLTensor) else None
            layout[key] = (weight.shape, weight.dtype, ggml)
        metadata[0] = layout
    dist.broadcast_object_list(metadata, src=0)
    if isinstance(metadata[0], str):
        raise TypeError(metadata[0])

    result = {}
    for key, (shape, dtype, ggml) in metadata[0].items():
        tensor = torch.empty(shape, dtype=dtype, device=AI_DEVICE)
        if source:
            weight = weights[key]
            tensor.copy_(weight.data if ggml else weight, non_blocking=True)
        dist.broadcast(tensor, src=0)
        if cpu_offload:
            # Finish the device-to-host copy before releasing the staging buffer.
            tensor = tensor.cpu()
        result[key] = GGMLTensor(tensor, *ggml) if ggml else tensor

    if cpu_offload:
        torch_device_module.empty_cache()
    logger.info(f"Weights distributed across {dist.get_world_size()} devices on {'cpu' if cpu_offload else AI_DEVICE}")
    return result


def load_weights(checkpoint_path, cpu_offload=False, remove_key=None, load_from_rank0=False, include_keys=None):
    if not load_from_rank0 or not dist.is_initialized():
        return _read_weights(checkpoint_path, remove_key, include_keys)
    with sync_rank_errors("Checkpoint loading"):
        weights = _read_weights(checkpoint_path, remove_key, include_keys) if dist.get_rank() == 0 else None
    return broadcast_weights(weights, cpu_offload)
