# SPDX-License-Identifier: Apache-2.0
"""Checkpoint staging for resident, single-device H3 inference on ROCm."""

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import torch
from loguru import logger


def validate_config(config):
    if not torch.version.hip or not torch.cuda.is_available() or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1151" or not hasattr(torch.cuda, "_compile_kernel"):
        raise ValueError("H3 ROCm WMMA requires gfx1151 and PyTorch with HIP kernel compilation")
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() != 1:
        raise ValueError("H3 ROCm WMMA requires a single rank")
    unsupported = (
        "cpu_offload",
        "cpu_weight_store",
        "tensor_parallel",
        "seq_parallel",
        "warmup",
        "vae_use_compile",
        "use_compile",
        "use_fused_qkv",
        "dit_quantized",
        "text_encoder_quantized",
        "video_vae_quantized",
    )
    for name in unsupported:
        if config.get(name):
            raise ValueError(f"H3 ROCm WMMA does not support {name}")
    if config.get("lora_mode", "merge") != "merge" or config.get("feature_caching", "NoCaching") != "NoCaching":
        raise ValueError("H3 ROCm WMMA requires merged adapters and NoCaching")
    if config.get("h3_rocm_sparse", False) and config.get("infer_steps") != 4:
        raise ValueError("The H3 ROCm sparse schedule requires exactly four inference steps")


def _read_shard(path):
    # Only fault in tensors used with persistent AdaLN tables. These reads
    # are advisory. The regular safetensors loader still validates the file.
    with path.open("rb", buffering=0) as f:
        size = int.from_bytes(f.read(8), "little")
        if not 0 < size <= 100_000_000:
            return
        header = json.loads(f.read(size))
        ranges = sorted(item["data_offsets"] for name, item in header.items() if name != "__metadata__" and ".adaln_proj." not in name and not name.startswith(("time_embedder.", "norm_out.linear.")))
        buf = memoryview(bytearray(4 << 20))
        for start, end in ranges:
            f.seek(8 + size + start)
            while start < end:
                n = f.readinto(buf[: end - start])
                if not n:
                    return
                start += n


@contextmanager
def prefetch_dit(config, partition):
    if not config.get("h3_rocm_prefetch", False):
        yield
        return
    files = (Path(config["model_path"]) / partition).glob("*.safetensors")
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(_read_shard, path) for path in files]
        yield
        for job in jobs:
            try:
                job.result()
            except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
                logger.warning("Skipping MiniMax-H3 checkpoint prefetch: {}", exc)


def stage_weights(tensors, device):
    """Overlap CPU copies with DMA, waiting for each slot before reusing it."""
    if not tensors or torch.device(device).type != "cuda":
        return {k: t.to(device=device) for k, t in tensors.items()}
    capacity = max(t.nbytes for t in tensors.values())
    buffers = [torch.empty(capacity, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
    events = [None, None]
    stream = torch.cuda.current_stream(device=device)
    result = {}
    try:
        for i, (key, tensor) in enumerate(tensors.items()):
            if tensor.nbytes < 65536 or not tensor.is_contiguous() or tensor.device.type != "cpu":
                result[key] = tensor.to(device=device)
                continue
            j = i % 2
            if events[j] is not None:
                events[j].synchronize()
            tmp = buffers[j][: tensor.nbytes].view(tensor.dtype).view(tensor.shape)
            tmp.copy_(tensor)
            result[key] = tmp.to(device=device, non_blocking=True)
            events[j] = stream.record_event()
    finally:
        stream.synchronize()
    return result
