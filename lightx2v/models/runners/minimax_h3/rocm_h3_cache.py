# SPDX-License-Identifier: Apache-2.0
"""Condition a single H3 Ref2AV request before loading the diffusion model."""

import gc
import hashlib
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import torch
from loguru import logger
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

from lightx2v.models.networks.minimax_h3.packing_ref2av import sample_reference_video_frames
from lightx2v.utils.envs import GET_DTYPE


def _digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()


def _reference_key(ref):
    # Hash the prepared pixels, including resizing, resampling and clipping.
    if ref.kind == "image":
        return ref.kind, ref.image.mode, ref.image.size, hashlib.sha256(ref.image.tobytes()).hexdigest()
    frames = ref.frames
    pixels = memoryview(frames) if frames.flags.c_contiguous else frames.tobytes()
    return ref.kind, frames.shape, str(frames.dtype), hashlib.sha256(pixels).hexdigest()


def _cache_paths(runner, refs, prompt, cache_dir, config_path, device):
    cfg = runner.config
    if not cache_dir or any(ref.kind not in ("image", "video") or ref.has_audio for ref in refs):
        return [None] * len(refs), None
    if cfg.get("video_vae_quantized") or cfg.get("text_encoder_quantized") or cfg.get("cpu_weight_store"):
        return [None] * len(refs), None
    cache = Path(cache_dir)
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    root = Path(cfg["model_path"])
    # Checkpoint directories are immutable during an inference job. Include
    # replacement and in-place edits without reading entire model shards.
    stamps = []
    for name in ("vae", "audio_vae", "processor", "tokenizer", "text_encoder"):
        folder = root / name if name in ("vae", "audio_vae") else Path(cfg.get(f"{name}_path", root / name))
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                stat = path.stat()
                stamps.append((str(path.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))

    geometry = runner.request_height, runner.request_width, runner.request_num_frames
    runtime = torch.__version__, torch.version.hip, str(device), str(GET_DTYPE()), version("transformers")
    if device.type == "cuda":
        runtime += (torch.cuda.get_device_name(device),)
    config = hashlib.sha256(Path(config_path).read_bytes()).hexdigest() if config_path else None
    options = {k: v for k, v in cfg.items() if k.startswith(("vae_", "video_vae_", "text_encoder_", "qwen3vl_", "reference_", "h3_rocm_wmma"))}
    # Bump the schema if the model, preprocessing or encoding semantics change.
    scope = _digest(["ref2av-v1", root.resolve(), stamps, geometry, runtime, config, options])
    keys = [_reference_key(ref) for ref in refs]
    paths = [cache / f"latent-{_digest([scope, key])}.safetensors" for key in keys]
    return paths, cache / f"prompt-{_digest([scope, keys, prompt])}.safetensors"


def _read(path):
    if path is None or not path.is_file():
        return {}
    try:
        with safe_open(path, framework="pt", device="cpu") as data:
            if data.metadata() == {"key": path.stem}:
                return {name: data.get_tensor(name) for name in data.keys()}
    except (OSError, SafetensorError):
        logger.warning("Ignoring unreadable H3 conditioning cache entry {}", path.name)
    return {}


def _write(path, tensors):
    if path is None:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        save_file({name: value.detach().cpu().contiguous() for name, value in tensors.items()}, str(tmp), metadata={"key": path.stem})
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _warm_file(path):
    # Warm the filesystem cache without retaining a second copy of a shard.
    buffer = bytearray(4 << 20)
    with path.open("rb", buffering=0) as stream:
        while stream.readinto(buffer):
            pass


@contextmanager
def _prefetch_qwen(config, *, cached=False):
    if cached or not config.get("h3_rocm_prefetch", False) or config.get("text_encoder_quantized"):
        yield
        return
    folder = Path(config.get("text_encoder_path", Path(config["model_path"]) / "text_encoder"))
    with ThreadPoolExecutor(max_workers=2) as pool:
        reads = [pool.submit(_warm_file, path) for path in sorted(folder.glob("*.safetensors"))]
        yield
        for read in reads:
            read.result()


@contextmanager
def _reference_vae(runner):
    # This VAE is discarded before Qwen runs. Leave the decoder on CPU
    # and keep both encoder modules resident across all missing references.
    runner.video_vae, runner.audio_vae = runner.load_vae()
    vae = runner.video_vae
    try:
        if vae.cpu_offload and vae._cpu_weight_sources is None and vae.decoder.block_offload_runner is None and not vae.encode_parallel:
            vae.encoder.to(vae.execution_device)
            vae.quant_conv.to(vae.execution_device)
            vae.cpu_offload = False
        with torch.no_grad():
            yield
    finally:
        runner.video_vae = runner.audio_vae = None
        del vae
        gc.collect()
        torch.cuda.empty_cache()


def _encode_latents(runner, refs, paths):
    cached = [_read(path).get("latent") for path in paths]
    missing = [i for i, value in enumerate(cached) if value is None]
    if any(paths):
        logger.info("MiniMax-H3 reference cache hits: {} of {}", len(refs) - len(missing), len(refs))
    if missing:
        with _reference_vae(runner):
            if paths[0] is None:
                return runner._encode_references(refs)
            # The VAE resets its posterior RNG for each independent reference.
            fresh, _ = runner._encode_references([refs[i] for i in missing])
        for i, value in zip(missing, fresh, strict=True):
            cached[i] = value
            _write(paths[i], {"latent": value})
    for ref, value in zip(refs, cached, strict=True):
        ref.num_latent_frames, ref.latent_height, ref.latent_width = value.shape[2:]
    return cached, []


@torch.inference_mode()
def _encode_prompt(runner, prompt, **inputs):
    encoder = runner.load_text_encoder()[0]
    try:
        return encoder.infer(prompt, **inputs)
    finally:
        encoder.unload_text_encoder()
        encoder.unload_vision_encoder()


def prepare_keyframes(runner, prompt, keyframes):
    """Run i2av/fl2av keyframes and text in separate memory phases."""
    with _prefetch_qwen(runner.config), _reference_vae(runner):
        latents = runner._encode_keyframes(keyframes)
    return latents, _encode_prompt(runner, prompt, image_list=keyframes)


def prepare_conditions(runner, prompt, sources, cache_dir, config_path):
    """Stage VAE and Qwen separately. Pass a private cache directory to enable reuse."""
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        raise ValueError("Staged Ref2AV conditioning requires a single process")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    audio_config = Path(runner.config["model_path"]) / "audio_vae" / "config.json"
    rate = json.loads(audio_config.read_text(encoding="utf-8"))["sampling_rate"]
    if int(runner.config.get("audio_sampling_rate", rate)) != rate:
        raise ValueError("audio_sampling_rate must match the H3 audio VAE checkpoint")
    inputs = {kind: [items] if isinstance(items, (str, os.PathLike)) else items for kind, items in sources.items() if items is not None}
    refs = runner._prepare_references(inputs, audio_sampling_rate=rate)
    paths, text = _cache_paths(runner, refs, prompt, cache_dir, config_path, device)
    data = _read(text)
    hit = data.keys() == {"prompt_embeds", "text_token_tags"}
    if text is not None:
        logger.info("MiniMax-H3 prompt embedding cache hit: {}", hit)
    with _prefetch_qwen(runner.config, cached=hit):
        latents = _encode_latents(runner, refs, paths)
    if hit:
        # Qwen normally sets these timestamps while sampling video frames.
        for ref in refs:
            if ref.kind == "video":
                _, ref.block_timestamps = sample_reference_video_frames(ref.frames)
        embeddings = {k: v.to(device) for k, v in data.items()}
    else:
        embeddings = _encode_prompt(runner, prompt, references=refs)
        _write(text, embeddings)
    return refs, latents, embeddings
