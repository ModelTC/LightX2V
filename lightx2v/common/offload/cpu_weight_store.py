"""Preload immutable CPU tensors for independent block-offload jobs on Linux."""

import argparse
import hashlib
import json
import os
import re
import signal
import socket
import struct
import sys
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch
from loguru import logger
from safetensors import safe_open
from safetensors.torch import load_file

from lightx2v.common.offload.block_layout import ALIGNMENT_BYTES
from lightx2v.common.offload.shared_pinned_arena import SharedPinnedArena, SharedWeightManifest, TensorSpec

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
_FLOAT_DTYPES = frozenset(_DTYPES.values())
_SAFETENSORS_DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
    "I8": torch.int8,
    "U8": torch.uint8,
    "I32": torch.int32,
    "I64": torch.int64,
}
_TORCH_TO_SAFETENSORS_DTYPE = {dtype: name for name, dtype in _SAFETENSORS_DTYPES.items()}
_SUPPORTED_STORE_DTYPES = frozenset(_SAFETENSORS_DTYPES.values())
_MAX_CATALOG_BYTES = 32 * 1024**2
_STORE_CONNECT_TIMEOUT_SECONDS = 20 * 60


def block_contiguous_manifest(tensors, signature, *, block_prefix, alignment=4096):
    """Pack each numbered block contiguously at 256B tensor alignment on page boundaries.

    Every tensor within a block shares one indivisible CUDA host registration range
    (``register_with_previous=True``), matching ``BlockLayout`` alignment so workers
    can bind ``BlockBuffer`` directly onto the shared arena without private copies.
    """
    pattern = re.compile(rf"^{re.escape(block_prefix)}(\d+)\.(.+)$")
    blocks: dict[int, list[tuple[str, str]]] = {}
    non_block: list[str] = []
    for name in tensors:
        match = pattern.match(name)
        if match is not None:
            blocks.setdefault(int(match.group(1)), []).append((match.group(2), name))
        else:
            non_block.append(name)
    if not blocks:
        raise ValueError(f"No tensors matched block prefix {block_prefix!r}")

    offset = 0
    specs = []
    for block_idx in sorted(blocks):
        for index, (_, name) in enumerate(sorted(blocks[block_idx])):
            tensor = tensors[name]
            step_align = alignment if index == 0 else ALIGNMENT_BYTES
            offset = (offset + step_align - 1) // step_align * step_align
            nbytes = tensor.numel() * tensor.element_size()
            specs.append(
                TensorSpec(
                    name=name,
                    offset=offset,
                    nbytes=nbytes,
                    dtype=str(tensor.dtype).removeprefix("torch."),
                    storage_shape=tuple(tensor.shape),
                    register_with_previous=index > 0,
                )
            )
            offset += nbytes

    for name in sorted(non_block):
        tensor = tensors[name]
        offset = (offset + alignment - 1) // alignment * alignment
        nbytes = tensor.numel() * tensor.element_size()
        specs.append(
            TensorSpec(
                name=name,
                offset=offset,
                nbytes=nbytes,
                dtype=str(tensor.dtype).removeprefix("torch."),
                storage_shape=tuple(tensor.shape),
                register_with_previous=False,
            )
        )
        offset += nbytes

    total_nbytes = (offset + alignment - 1) // alignment * alignment
    return SharedWeightManifest(nbytes=total_nbytes, tensors=tuple(specs), weight_signature=signature, alignment=alignment)


@dataclass(frozen=True)
class WeightLayout:
    """Build the layout consumed by a model from payload-free checkpoint tensors."""

    name: str
    manifest: Callable[[dict[str, torch.Tensor], str], SharedWeightManifest]
    loaded_dtype: Callable[[str, torch.dtype], torch.dtype] | None = None
    sidecar: tuple[str, Callable[[Path], dict[str, torch.Tensor]]] | None = None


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
        return _TORCH_TO_SAFETENSORS_DTYPE[self.tensor.dtype]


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
    if config.get("dit_quantized"):
        scheme = config.get("dit_quant_scheme", "Default")
        if scheme == "Default" or "gguf" in scheme:
            raise ValueError(f"cpu_weight_store does not support dit_quant_scheme={scheme!r}")
    parallel = config.get("parallel")
    if isinstance(parallel, dict):
        if int(parallel.get("tensor_p_size", 1)) > 1 or int(parallel.get("pp_size", 1)) > 1 or parallel.get("phase_aware", False):
            raise ValueError("cpu_weight_store supports seq_parallel and cfg_parallel, not tensor_parallel or pipefusion_parallel")
    incompatible = (
        "text_encoder_quantized",
        "video_vae_quantized",
        "text_encoder_disk_streaming",
        "dit_disk_streaming",
        "text_encoder_shared_cpu_weights",
        "video_vae_shared_cpu_weights",
        "text_encoder_tensor_parallel",
        "weight_auto_quant",
        "lazy_load",
        "t5_lazy_load",
        "dummy_model",
        "shared_cpu_weights",
        "cpu_offload_numa",
        "tensor_parallel",
        "pipefusion_parallel",
        "load_from_rank0",
        "adapter_model_path",
        "lora_configs",
        "use_tae",
        "video_super_resolution",
    )
    if enabled := [key for key in incompatible if config.get(key)]:
        raise ValueError(f"cpu_weight_store does not support {enabled}")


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


def _sidecar_path(checkpoint, filename):
    return (checkpoint if checkpoint.is_dir() else checkpoint.parent) / filename


def _signature(path, dtype, sidecar=None):
    files = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
    identity = []
    if sidecar is not None:
        files.append(sidecar)
    for file in files:
        try:
            stat = file.stat()
        except FileNotFoundError:
            if file != sidecar:
                raise
            identity.append((str(file), None))
        else:
            identity.append((str(file), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return hashlib.sha256(json.dumps((identity, str(dtype))).encode()).hexdigest()


def _read_weights(path):
    if path.suffix == ".safetensors":
        return load_file(path, device="cpu")
    if path.suffix in {".pt", ".pth"}:
        return torch.load(path, map_location="cpu", weights_only=True)
    raise ValueError(f"Expected a flat safetensors or PyTorch checkpoint: {path}")


def _target_dtype(source_dtype, target_dtype):
    if target_dtype is not None and source_dtype in _FLOAT_DTYPES:
        return target_dtype
    return source_dtype


def _preload(path, dtype, numa_node, layout=None):
    sidecar = _sidecar_path(path, layout.sidecar[0]) if layout and layout.sidecar else None
    signature = _signature(path, dtype, sidecar)
    extra = layout.sidecar[1](sidecar) if sidecar is not None and sidecar.exists() else {}

    def loaded_dtype(key, source_dtype):
        return layout.loaded_dtype(key, source_dtype) if layout and layout.loaded_dtype else _target_dtype(source_dtype, dtype)

    files = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
    tensors = None
    metadata = {}
    if len(files) == 1 and files[0].suffix != ".safetensors":
        tensors = _read_weights(files[0])
        if not all(isinstance(t, torch.Tensor) and t.dtype in _SUPPORTED_STORE_DTYPES for t in tensors.values()):
            raise ValueError(f"Unsupported tensor dtype in {path}")
        metadata = {key: torch.empty(value.shape, dtype=loaded_dtype(key, value.dtype), device="meta") for key, value in tensors.items()}
    else:
        # Plan offsets from headers, then stream each safetensors shard tensor-by-tensor
        # into its final position in the common arena without materializing whole files.
        for file in files:
            with safe_open(file, framework="pt", device="cpu") as shard:
                for key in shard.keys():
                    header = shard.get_slice(key)
                    source_dtype = _SAFETENSORS_DTYPES.get(header.get_dtype())
                    if key in metadata or source_dtype is None:
                        raise ValueError(f"Duplicate or unsupported tensor {key} in {file}")
                    metadata[key] = torch.empty(header.get_shape(), dtype=loaded_dtype(key, source_dtype), device="meta")
    if not metadata:
        raise ValueError(f"Empty checkpoint: {path}")
    metadata.update({key: value.to(device="meta") for key, value in extra.items()})
    manifest = layout.manifest(metadata, signature) if layout else SharedWeightManifest.from_tensors(metadata, weight_signature=signature, alignment=4096)
    arena = SharedPinnedArena.create(manifest=manifest, numa_node=numa_node, register_cuda=False, auto_remove=True)
    try:
        views = arena.tensor_views()

        def copy_weight(key, tensor):
            if key in extra:
                return  # Calibration overrides an inline tensor with the same name.
            target = views[key]
            if layout and layout.loaded_dtype:
                intermediate = layout.loaded_dtype(key, tensor.dtype)
                if intermediate != target.dtype:
                    tensor = tensor.to(intermediate)
            target.copy_(tensor)

        if tensors is not None:
            for key in list(tensors):
                copy_weight(key, tensors.pop(key))
        else:
            for file in files:
                with safe_open(file, framework="pt", device="cpu") as shard:
                    for key in shard.keys():
                        copy_weight(key, shard.get_tensor(key))
        for key, tensor in extra.items():
            views[key].copy_(tensor)
        if _signature(path, dtype, sidecar) != signature:
            raise RuntimeError(f"Checkpoint changed during preload: {path}")
    except BaseException:
        arena.close()
        raise
    logger.info("Preloaded {}: shmid={}, {:.3f} GiB", path, arena.shmid, arena.nbytes / 1024**3)
    return arena


def _encode_envelope(payload_dict):
    return json.dumps(payload_dict, separators=(",", ":")).encode()


def _store_connect_timeout(timeout=None):
    if timeout is not None:
        value = float(timeout)
    elif env := os.getenv("LIGHTX2V_CPU_WEIGHT_STORE_TIMEOUT"):
        value = float(env)
    else:
        return _STORE_CONNECT_TIMEOUT_SECONDS
    if value <= 0:
        raise ValueError(f"CPU weight store connect timeout must be positive, got {value}")
    return value


def _send_connection_payload(connection, get_payload):
    with connection:
        if not _same_user(connection):
            return
        connection.settimeout(5)
        try:
            connection.sendall(get_payload())
        except (ConnectionError, TimeoutError, OSError):
            pass


def serve(name, files, dtype=None, numa_node=None, *, layouts=None):
    """Publish a fixed catalog, exposing live loading/ready/failed status on the socket.

    ``dtype`` may be a single ``torch.dtype`` / ``None`` or a per-path mapping
    keyed by the raw ``Path`` entries in ``files``.
    """
    started = time.perf_counter()
    total = len(files)
    pid = os.getpid()
    stop_event = threading.Event()
    received_signal = [None]
    state_lock = threading.Lock()
    state = {"payload": _encode_envelope({"status": "loading", "pid": pid, "loaded": 0, "total": total, "current": None})}

    def set_state(envelope):
        encoded = _encode_envelope(envelope)
        if len(encoded) > _MAX_CATALOG_BYTES:
            raise ValueError("CPU weight store catalog is too large")
        with state_lock:
            state["payload"] = encoded

    def get_payload():
        with state_lock:
            return state["payload"]

    installed_signals = {}
    if threading.current_thread() is threading.main_thread():

        def _handle_shutdown(signum, _frame):
            received_signal[0] = signum
            stop_event.set()

        for sig in (signal.SIGTERM, signal.SIGINT):
            installed_signals[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_shutdown)

    try:
        with socket.socket(socket.AF_UNIX) as server, ExitStack() as owners, ThreadPoolExecutor(max_workers=16, thread_name_prefix="weight-store") as pool:
            server.bind(_address(name))
            server.listen(128)
            server.settimeout(0.5)

            def _accept_loop():
                while not stop_event.is_set():
                    try:
                        connection, _ = server.accept()
                    except socket.timeout:
                        continue
                    except OSError:
                        break
                    pool.submit(_send_connection_payload, connection, get_payload)

            accept_thread = threading.Thread(target=_accept_loop, name=f"weight-store-accept-{name}", daemon=True)
            accept_thread.start()
            try:
                catalog = {}
                for index, raw_path in enumerate(files):
                    if stop_event.is_set():
                        break
                    key_path = Path(raw_path)
                    set_state({"status": "loading", "pid": pid, "loaded": index, "total": total, "current": str(key_path)})
                    layout = (layouts or {}).get(key_path)
                    entry_dtype = dtype.get(key_path) if isinstance(dtype, Mapping) else dtype
                    path = key_path.resolve(strict=True) if key_path.is_dir() else _checkpoint_path(key_path)
                    if str(path) in catalog:
                        raise ValueError(f"Duplicate checkpoint: {path}")
                    arena = owners.enter_context(_preload(path, entry_dtype, numa_node, layout))
                    catalog[str(path)] = {"shmid": arena.shmid, "layout": layout.name if layout else "native", "manifest": arena.manifest.to_dict()}
                    if layout and layout.sidecar:
                        catalog[str(path)]["sidecar"] = layout.sidecar[0]
                if not stop_event.is_set():
                    set_state({"status": "ready", "pid": pid, "catalog": catalog})
                    logger.info("CPU weight store '{}' ready ({} entries, pid={}, preload={:.3f}s)", name, len(catalog), pid, time.perf_counter() - started)
                    while not stop_event.wait(timeout=1.0):
                        pass
                if received_signal[0] is not None:
                    logger.info("CPU weight store '{}' shutting down cleanly (signal={})", name, signal.Signals(received_signal[0]).name)
            except BaseException as error:
                if not isinstance(error, (KeyboardInterrupt, SystemExit)):
                    try:
                        set_state({"status": "failed", "pid": pid, "error": str(error)})
                    except Exception:
                        pass
                raise
            finally:
                stop_event.set()
                accept_thread.join(timeout=2.0)
    finally:
        for sig, previous in installed_signals.items():
            signal.signal(sig, previous)


def _fetch_store_message(address, *, connect_timeout, read_timeout=10.0):
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(connect_timeout)
        client.connect(address)
        if not _same_user(client):
            raise PermissionError("CPU weight store belongs to a different user")
        client.settimeout(read_timeout)
        with client.makefile("rb") as stream:
            raw = stream.read(_MAX_CATALOG_BYTES + 1)
    if len(raw) > _MAX_CATALOG_BYTES:
        raise ValueError("CPU weight store catalog is too large")
    return json.loads(raw)


def query_store_status(name, *, timeout=5.0):
    """Return a concise status snapshot for a named CPU weight store."""
    address = _address(name)
    try:
        data = _fetch_store_message(address, connect_timeout=timeout, read_timeout=timeout)
    except (ConnectionRefusedError, FileNotFoundError, TimeoutError):
        return {"status": "not_running", "name": name}
    if isinstance(data, dict) and "status" in data:
        summary = {"name": name, "status": data["status"]}
        for field in ("pid", "loaded", "total", "current", "error"):
            if field in data:
                summary[field] = data[field]
        if data["status"] == "ready" and isinstance(data.get("catalog"), dict):
            summary["entries"] = len(data["catalog"])
        return summary
    return {"name": name, "status": "ready", "entries": len(data) if isinstance(data, dict) else 0}


def _read_catalog(name, *, timeout=None):
    address = _address(name)
    effective_timeout = _store_connect_timeout(timeout)
    deadline = time.monotonic() + effective_timeout
    waiting_connect = False
    last_loading = None
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            data = _fetch_store_message(address, connect_timeout=remaining, read_timeout=10.0)
        except (ConnectionRefusedError, BlockingIOError, TimeoutError):
            if not waiting_connect:
                logger.info(
                    "Waiting for CPU weight store '{}' to listen (not started or wrong store name?); retrying once per second for up to {:g} seconds",
                    name,
                    effective_timeout,
                )
                waiting_connect = True
        else:
            if isinstance(data, dict) and "status" in data:
                status = data["status"]
                if status == "ready":
                    return data["catalog"]
                if status == "failed":
                    raise RuntimeError(f"CPU weight store {name!r} failed during preload: {data.get('error', 'unknown error')}")
                if status == "loading":
                    progress = (data.get("loaded", 0), data.get("total", 0), data.get("current"))
                    if progress != last_loading:
                        logger.info("Waiting for CPU weight store '{}' (loading {}/{}: {})", name, progress[0], progress[1], progress[2] or "initializing")
                        last_loading = progress
                else:
                    raise RuntimeError(f"Unexpected CPU weight store status for {name!r}: {status!r}")
            else:
                return data
        time.sleep(max(0, min(1, deadline - time.monotonic())))
    raise TimeoutError(f"Timed out after {effective_timeout:g} seconds waiting to connect to CPU weight store {name!r}")


def attach_checkpoint(name, checkpoint, dtype, *, register_cuda, layout="native", timeout=None):
    """Attach RAM views, consulting only file identities (never checkpoint bytes).

    A derived tensor keeps its arena mapping/registration alive via its storage.
    """
    catalog = _read_catalog(name, timeout=timeout)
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
        sidecar_name = entry.get("sidecar") if entry else None
        sidecar = _sidecar_path(path, sidecar_name) if sidecar_name else None
        if entry is None or entry["manifest"]["weight_signature"] != _signature(path, dtype, sidecar):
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
    parser.add_argument("--status", action="store_true", help="Query store status and exit (0=ready, 2=loading, 1=not_running/failed)")
    parser.add_argument("checkpoints", nargs="*", help="Explicit, immutable .safetensors or .pth/.pt files")
    args = parser.parse_args()
    if args.status:
        status = query_store_status(args.name)
        print(json.dumps(status))
        raise SystemExit(0 if status["status"] == "ready" else 2 if status["status"] == "loading" else 1)
    if not args.checkpoints:
        parser.error("the following arguments are required: checkpoints")
    try:
        serve(args.name, args.checkpoints, _DTYPES.get(args.dtype), args.numa_node)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
