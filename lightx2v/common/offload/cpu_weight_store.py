"""Preload immutable CPU tensors for independent block-offload jobs on Linux."""

import argparse
import hashlib
import json
import os
import socket
import struct
import sys
import time
from collections.abc import Callable
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch
from loguru import logger
from safetensors import safe_open
from safetensors.torch import load_file

from lightx2v.common.offload.shared_pinned_arena import SharedPinnedArena, SharedWeightManifest

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
_MAX_CATALOG_BYTES = 32 * 1024**2
_STORE_CONNECT_TIMEOUT_SECONDS = 20 * 60


@dataclass(frozen=True)
class WeightLayout:
    """Build the layout consumed by a model from payload-free checkpoint tensors."""

    name: str
    manifest: Callable[[dict[str, torch.Tensor], str], SharedWeightManifest]


@dataclass
class AttachedCheckpoint:
    tensors: dict[str, torch.Tensor]
    arenas: list[SharedPinnedArena]


@dataclass
class _TensorHeader:
    tensor: torch.Tensor

    def get_shape(self):
        return self.tensor.shape

    def get_dtype(self):
        return {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32"}[self.tensor.dtype]


class _ResidentShard:
    """Subset of the CPU safetensors reader used by native component loaders."""

    def __init__(self, checkpoint):
        self.tensors = checkpoint.tensors

    def keys(self):
        return self.tensors.keys()

    def get_slice(self, key):
        return _TensorHeader(self.tensors[key])

    def get_tensor(self, key):
        return self.tensors[key]


def open_cpu_shard(path, store=None, *, layout="native", register_cuda=False):
    if store is None:
        return safe_open(path, framework="pt", device="cpu")
    checkpoint = attach_checkpoint(store, path, None, register_cuda=register_cuda, layout=layout)
    return nullcontext(_ResidentShard(checkpoint))


def validate_cpu_weight_store(config):
    from lightx2v.utils.envs import GET_DTYPE, GET_SENSITIVE_DTYPE

    model_task = (config["model_cls"], config.get("task"))
    is_h3 = config["model_cls"] == "minimax_h3"
    if not is_h3 and model_task not in {("wan2.1", "t2v"), ("wan2.2_moe", "i2v")}:
        raise ValueError("cpu_weight_store supports Wan2.1 T2V, Wan2.2 MoE I2V and MiniMax-H3")
    if model_task == ("wan2.2_moe", "i2v") and config.get("use_image_encoder", True):
        raise ValueError("Wan2.2 MoE I2V cpu_weight_store requires use_image_encoder=false")
    if sys.platform != "linux" or os.getenv("PLATFORM", "cuda") != "cuda":
        raise ValueError("cpu_weight_store requires Linux/CUDA")
    if not config.get("cpu_offload") or config.get("offload_granularity") != "block":
        raise ValueError("cpu_weight_store requires cpu_offload=true and offload_granularity='block'")
    if not isinstance(config["cpu_weight_store"], str) or not config["cpu_weight_store"]:
        raise ValueError("cpu_weight_store must name a running CPU weight store")
    incompatible = (
        "dit_quantized",
        "text_encoder_quantized",
        "video_vae_quantized",
        "text_encoder_disk_streaming",
        "dit_disk_streaming",
        "text_encoder_shared_cpu_weights",
        "video_vae_shared_cpu_weights",
        "text_encoder_tensor_parallel",
        "t5_quantized",
        "weight_auto_quant",
        "lazy_load",
        "t5_lazy_load",
        "dummy_model",
        "shared_cpu_weights",
        "cpu_offload_numa",
        "cpu_offload_block_contiguous",
        "parallel",
        "tensor_parallel",
        "adapter_model_path",
        "lora_configs",
        "distill_method",
        "use_tae",
        "video_super_resolution",
    )
    if enabled := [key for key in incompatible if config.get(key)]:
        raise ValueError(f"cpu_weight_store does not support {enabled}")
    if not is_h3 and GET_DTYPE() != GET_SENSITIVE_DTYPE():
        raise ValueError("cpu_weight_store requires the same DiT dtype for all layers")


def _address(name):
    """Abstract sockets disappear on process death; shmids are IPC-namespace local."""
    if not isinstance(name, str) or not name or not name.isascii() or not name.replace("-", "").replace("_", "").isalnum() or len(name) > 48:
        raise ValueError("CPU weight store name must be 1-48 ASCII letters, digits, '-' or '_'")
    return f"\0lightx2v-weights-v1.{os.geteuid()}.{os.stat('/proc/self/ns/ipc').st_ino}.{name}"


def _same_user(connection):
    credentials = connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("iII"))
    return struct.unpack("iII", credentials)[1] == os.geteuid()


def _checkpoint_path(path):
    """Retain the checkpoint name even when it links to an extensionless HF blob."""
    path = Path(path)
    return path.parent.resolve(strict=True) / path.name


def _signature(path, dtype):
    files = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
    identity = []
    for file in files:
        stat = file.stat()
        identity.append((str(file), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return hashlib.sha256(json.dumps((identity, str(dtype))).encode()).hexdigest()


def _read_weights(path):
    if path.suffix == ".safetensors":
        return load_file(path, device="cpu")
    if path.suffix in {".pt", ".pth"}:
        return torch.load(path, map_location="cpu", weights_only=True)
    raise ValueError(f"Expected a flat safetensors or PyTorch checkpoint: {path}")


def _preload(path, dtype, numa_node, layout=None):
    signature = _signature(path, dtype)
    files = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
    tensors = None
    metadata = {}
    if len(files) == 1:
        tensors = _read_weights(files[0])
        if not all(isinstance(t, torch.Tensor) and t.dtype in _DTYPES.values() for t in tensors.values()):
            raise ValueError(f"Expected unquantized floating-point weights in {path}")
        metadata = {key: torch.empty(value.shape, dtype=dtype or value.dtype, device="meta") for key, value in tensors.items()}
    else:
        # A fused projection may span files. Plan offsets from headers, then
        # stream each shard once into its final position in the common arena.
        dtypes = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
        for file in files:
            with safe_open(file, framework="pt", device="cpu") as shard:
                for key in shard.keys():
                    header = shard.get_slice(key)
                    if key in metadata or header.get_dtype() not in dtypes:
                        raise ValueError(f"Duplicate or unsupported tensor {key} in {file}")
                    metadata[key] = torch.empty(header.get_shape(), dtype=dtype or dtypes[header.get_dtype()], device="meta")
    if not metadata:
        raise ValueError(f"Empty checkpoint: {path}")
    manifest = layout.manifest(metadata, signature) if layout else SharedWeightManifest.from_tensors(metadata, weight_signature=signature, alignment=4096)
    arena = SharedPinnedArena.create(manifest=manifest, numa_node=numa_node, register_cuda=False, auto_remove=True)
    try:
        views = arena.tensor_views()
        for file in files:
            shard = tensors if tensors is not None else _read_weights(file)
            for key in list(shard):
                views[key].copy_(shard.pop(key))
        if _signature(path, dtype) != signature:
            raise RuntimeError(f"Checkpoint changed during preload: {path}")
    except BaseException:
        arena.close()
        raise
    logger.info("Preloaded {}: shmid={}, {:.3f} GiB", path, arena.shmid, arena.nbytes / 1024**3)
    return arena


def serve(name, files, dtype, numa_node=None, *, layouts=None):
    """Publish a fixed catalog only after every checkpoint is ready."""
    started = time.perf_counter()
    with socket.socket(socket.AF_UNIX) as server, ExitStack() as owners:
        server.bind(_address(name))
        catalog = {}
        for path in files:
            layout = (layouts or {}).get(Path(path))
            path = Path(path).resolve(strict=True) if Path(path).is_dir() else _checkpoint_path(path)
            if str(path) in catalog:
                raise ValueError(f"Duplicate checkpoint: {path}")
            arena = owners.enter_context(_preload(path, dtype, numa_node, layout))
            catalog[str(path)] = {"shmid": arena.shmid, "layout": layout.name if layout else "native", "manifest": arena.manifest.to_dict()}
        payload = json.dumps(catalog, separators=(",", ":")).encode()
        if len(payload) > _MAX_CATALOG_BYTES:
            raise ValueError("CPU weight store catalog is too large")
        server.listen()
        logger.info("CPU weight store '{}' ready ({} entries, pid={}, preload={:.3f}s)", name, len(catalog), os.getpid(), time.perf_counter() - started)
        while True:
            connection, _ = server.accept()
            with connection:
                if _same_user(connection):
                    connection.settimeout(5)
                    try:
                        connection.sendall(payload)
                    except (ConnectionError, TimeoutError):
                        pass


def _read_catalog(name):
    address = _address(name)
    deadline = time.monotonic() + _STORE_CONNECT_TIMEOUT_SECONDS
    waiting = False
    while (remaining := deadline - time.monotonic()) > 0:
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(remaining)
            try:
                client.connect(address)
            except (ConnectionRefusedError, BlockingIOError, TimeoutError):
                # An absent store and a bound socket still preloading both
                # refuse connections until serve() calls listen().
                if not waiting:
                    logger.info("Waiting for CPU weight store '{}' to listen; retrying once per second for up to {} seconds", name, _STORE_CONNECT_TIMEOUT_SECONDS)
                    waiting = True
            else:
                if not _same_user(client):
                    raise PermissionError("CPU weight store belongs to a different user")
                client.settimeout(10)
                with client.makefile("rb") as stream:
                    return stream.read(_MAX_CATALOG_BYTES + 1)
        time.sleep(max(0, min(1, deadline - time.monotonic())))
    raise TimeoutError(f"Timed out after {_STORE_CONNECT_TIMEOUT_SECONDS} seconds waiting to connect to CPU weight store {name!r}")


def attach_checkpoint(name, checkpoint, dtype, *, register_cuda, layout="native"):
    """Attach RAM views, consulting only file identities (never checkpoint bytes).

    A derived tensor keeps its arena mapping/registration alive via its storage.
    """
    payload = _read_catalog(name)
    if len(payload) > _MAX_CATALOG_BYTES:
        raise ValueError("CPU weight store catalog is too large")
    catalog = json.loads(payload)
    root = Path(checkpoint)
    if root.is_dir() and str(root.resolve(strict=True)) in catalog:
        paths = [root.resolve(strict=True)]
    elif root.is_dir():
        root = root.resolve(strict=True)
        paths = sorted(root.glob("*.safetensors"))
        published = {path for path in map(Path, catalog) if path.parent == root and path.suffix == ".safetensors"}
        if not paths or set(paths) != published:
            raise ValueError(f"CPU weight store {name!r} does not match the checkpoint shard set in {root}")
    else:
        paths = [_checkpoint_path(root)]
    views, arenas = {}, []
    for path in paths:
        entry = catalog.get(str(path))
        if entry is None or entry["manifest"]["weight_signature"] != _signature(path, dtype):
            raise ValueError(f"CPU weight store {name!r} has no matching snapshot of {path} at {dtype}; restart the preloader with the matching checkpoint and dtype")
        if entry["layout"] != layout:
            raise ValueError(f"Weight layout mismatch for {path}: expected {layout}, found {entry['layout']}; rerun preload with the inference configuration")
        manifest = SharedWeightManifest.from_dict(entry["manifest"])
        if views.keys() & manifest.by_name.keys():
            raise ValueError(f"Duplicate tensor names in checkpoint shards: {path}")
        arena = SharedPinnedArena.attach(entry["shmid"], manifest=manifest, register_cuda=register_cuda)
        arena.raw.untyped_storage()._lightx2v_weight_store_shmid = arena.shmid
        arenas.append(arena)
        views.update(arena.tensor_views())
        logger.info("Attached {} from CPU weight store '{}': shmid={}, pid={}", path, name, arena.shmid, os.getpid())
    return AttachedCheckpoint(views, arenas)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="Local store name used by the cpu_weight_store deployment option")
    parser.add_argument("--dtype", choices=[*_DTYPES, "original"], default="bf16", help="Resident dtype; use original to preserve mixed-precision checkpoints")
    parser.add_argument("--numa-node", type=int, help="Bind CPU pages to this NUMA node before populating them")
    parser.add_argument("checkpoints", nargs="+", help="Explicit, immutable .safetensors or .pth/.pt files")
    args = parser.parse_args()
    try:
        serve(args.name, args.checkpoints, _DTYPES.get(args.dtype), args.numa_node)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
