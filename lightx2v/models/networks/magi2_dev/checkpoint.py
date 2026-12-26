"""Map only the local rank's MAGI-2 heads. Keep oversized blocks in the host page cache."""

from collections import defaultdict
from pathlib import Path

import torch
from loguru import logger
from safetensors import safe_open
from torch import nn


class StreamedBlock(nn.Module):
    """Materialize a block on the compute device just for this forward, without a device-to-host copy."""

    def __init__(self, block, device):
        super().__init__()
        self.block = block
        self.device = device

    def forward(self, *args):
        weights = {key: value.to(self.device) for key, value in self.block.state_dict().items()}
        return torch.func.functional_call(self.block, weights, args, strict=True)


def _bytes(module):
    return sum(t.numel() * t.element_size() for t in module.state_dict().values())


@torch.no_grad()
def load_transformer(config, device, resident_gib):
    from inference.infra import parallel
    from inference.infra.checkpoint import _checkpoint_index, _read
    from inference.model.magi2 import Magi2Transformer

    directory = Path(config.evaluation_config.model_path)
    with torch.device("meta"):
        model = Magi2Transformer(config.arch_config)
    index = _checkpoint_index(str(directory))
    expected = model.state_dict()
    if expected.keys() != index.keys():
        missing = sorted(expected.keys() - index.keys())
        extra = sorted(index.keys() - expected.keys())
        raise ValueError(f"MAGI-2 checkpoint key mismatch: missing={missing[:5]}, extra={extra[:5]}")
    by_file = defaultdict(list)
    for key, path in index.items():
        by_file[path].append(key)
    mapped = {}
    for path, keys in sorted(by_file.items()):
        with safe_open(path, framework="pt", device="cpu") as shard:
            for key in keys:
                target = expected[key]
                tensor = _read(shard, model, key, target)
                if tensor.shape != target.shape or tensor.dtype != target.dtype:
                    raise ValueError(f"{key}: got {tensor.shape} {tensor.dtype}, expected {target.shape} {target.dtype}")
                mapped[key] = tensor
    model.load_state_dict(mapped, strict=True, assign=True)
    del mapped, expected
    # Non-persistent Fourier bands aren't part of the checkpoint.
    model.pre_adapter.rope.to_empty(device=device)
    model.reset_buffers()
    model.eval().requires_grad_(False)
    gib = 1024**3
    if parallel.is_main():
        logger.info(f"MAGI-2 mapped {len(index)} tensors in {len(by_file)} shards, {_bytes(model)/gib:.2f} GiB on rank 0, world={parallel.world_size()}")
    if device.type == "cpu":
        return model

    free, _ = torch.mlu.mem_get_info(device.index)
    largest = max(map(_bytes, model.block.layers))
    # Keep at least one streaming block plus activation/communication workspace free.
    budget = min(int(float(resident_gib) * gib), max(0, free - largest - 12 * gib))
    model.pre_adapter.to(device)
    model.post_adapter.to(device)
    used = _bytes(model.pre_adapter) + _bytes(model.post_adapter)
    streamed = 0
    for i, layer in enumerate(model.block.layers):
        nbytes = _bytes(layer)
        if used + nbytes <= budget:
            layer.to(device)
            used += nbytes
        else:
            model.block.layers[i] = StreamedBlock(layer, device)
            streamed += 1
    logger.info(f"rank {parallel.rank()}: {used/gib:.2f} GiB resident, {streamed} blocks streamed to {device}")
    return model.eval()
