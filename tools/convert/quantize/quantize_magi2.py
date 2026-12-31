"""Export a complete MAGI-2 directory with FP8 DiT and Qwen3.5 language projections for LightX2V."""

import argparse
import json
import math
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from lightx2v.common.offload.checkpoint_metadata import read_checkpoint_json
from lightx2v.common.quantization import quantize_weight_per_channel

INDEX = "model.safetensors.index.json"
SOURCE_BYTES = {"BF16": 2, "F32": 4}
DIT_WEIGHTS = (
    ".attention.linear_qkv.weight",
    ".attention.linear_proj.weight",
    ".mlp.gate_up_proj.weight",
    ".mlp.down_proj.weight",
    ".mlp.split_linear.weight",
    ".mlp.merge_linear.weight",
    ".mlp.shared_gate_up_proj.weight",
    ".mlp.shared_down_proj.weight",
    ".mlp.modality_gate_up_proj.weight",
    ".mlp.modality_down_proj.weight",
    ".mlp.moe_mlp.W_gate_up",
    ".mlp.moe_mlp.W_down",
)
TEXT_WEIGHTS = (
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".linear_attn.in_proj_qkv.weight",
    ".linear_attn.in_proj_z.weight",
    ".linear_attn.out_proj.weight",
)
COMPONENTS = {
    "base": ("block.layers.", DIT_WEIGHTS),
    "text_encoder": ("model.language_model.layers.", TEXT_WEIGHTS),
}
REQUIRED_ASSETS = (
    "base/audio_latent_stats.safetensors",
    "text_encoder/config.json",
    "text_encoder/tokenizer.json",
    "vae/Wan2.2_VAE.pth",
    "turbo_vae/model.safetensors",
    "turbo_vae/config.json",
    "ear_vae/pretrained_weight/ear_vae_44k.pyt",
)


def read_header(path):
    with safe_open(path, framework="pt") as checkpoint:
        header = {}
        for key in checkpoint.offset_keys():
            view = checkpoint.get_slice(key)
            header[key] = (view.get_dtype(), view.get_shape())
        return header


def plan_component(source, component):
    """Validate the native index and derive output shapes without touching tensor data."""
    prefix, suffixes = COMPONENTS[component]
    index = read_checkpoint_json(source / component / INDEX)
    weight_map = index["weight_map"]
    by_shard = defaultdict(set)
    for key, name in weight_map.items():
        by_shard[name].add(key)

    shards = {}
    count = total_size = 0
    for name, keys in sorted(by_shard.items()):
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"Invalid shard name {name!r}")
        path = Path(component) / name
        header = read_header(source / path)
        if header.keys() != keys:
            raise ValueError(f"Index does not match the tensors in {path}")
        for key in keys:
            dtype, shape = header[key]
            if not (key.startswith(prefix) and key.endswith(suffixes)):
                total_size += math.prod(shape) * SOURCE_BYTES[dtype]
                continue
            scale_key = key + "_scale"
            if dtype != "BF16" or scale_key in weight_map:
                raise ValueError(f"Expected an unquantized BF16 projection for {key}")
            header[key] = ("F8_E4M3", shape)
            header[scale_key] = ("F32", [*shape[:-1], 1])
            weight_map[scale_key] = name
            total_size += math.prod(shape) + 4 * math.prod(shape[:-1])
            count += 1
        shards[path] = header

    if not count:
        raise ValueError(f"No MAGI-2 projections found in {component}")
    index.setdefault("metadata", {}).update(total_size=total_size, quant_scheme="fp8-triton")
    print(f"{component}: {len(shards)} shards, {count} FP8 tensors, {total_size:,} output tensor bytes")
    return index, shards


def quantize_weight(tensor, device):
    # W_gate_up is 16 GiB. Chunk rows or experts, keeping the quantizer's last axis intact.
    chunk_size = max(1, (64 * 1024**2) // tensor[0].numel())
    weight = torch.empty_like(tensor, dtype=torch.float8_e4m3fn)
    scale = torch.empty((*tensor.shape[:-1], 1), dtype=torch.float32)
    for start in range(0, len(tensor), chunk_size):
        chunk = slice(start, start + chunk_size)
        weight[chunk], scale[chunk] = quantize_weight_per_channel(tensor[chunk].to(device), torch.float8_e4m3fn)
    return weight, scale


def quantize_shard(source, output, header, device):
    weights = {}
    with safe_open(source, framework="pt") as checkpoint:
        for key in checkpoint.offset_keys():
            tensor = checkpoint.get_tensor(key)
            if header[key][0] != "F8_E4M3":
                weights[key] = tensor
                continue
            weight, scale = quantize_weight(tensor, device)
            if not torch.isfinite(scale).all():
                raise ValueError(f"Non-finite FP8 scales for {key} in {source}")
            weights[key] = weight
            weights[key + "_scale"] = scale
        # Only completed shards are eligible for resume.
        temporary = output.with_suffix(".partial")
        save_file(weights, temporary, metadata=checkpoint.metadata())
    temporary.replace(output)


def quantize_shards(rank, source, output, jobs, devices):
    device = devices[rank]
    for path, header in jobs[rank :: len(devices)]:
        quantize_shard(source / path, output / path, header, device)
        print(f"[{device}] Saved {path}", flush=True)


def copy_assets(source, output, shards):
    for component in (*COMPONENTS, "vae", "turbo_vae", "ear_vae"):
        names = [path.name for path in shards if path.parent.name == component]
        ignore = shutil.ignore_patterns(".cache", ".git", INDEX, *names)
        shutil.copytree(source / component, output / component, ignore=ignore, dirs_exist_ok=True)
    for name in ("LICENSE", "NOTICE"):
        original = source / "base" / name
        if original.is_file():
            shutil.copy2(original, output / name)
    (output / ".gitattributes").write_text("".join(f"*.{ext} filter=lfs diff=lfs merge=lfs -text\n" for ext in ("safetensors", "pth", "pyt")), encoding="utf-8")


def prepare_output(source, output, shards, resume):
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Source and output directories must be separate")
    # Bind interrupted runs to the original files. A different checkpoint may have identical tensor shapes.
    marker = output / ".magi2-fp8-incomplete.json"
    stamps = {str(path): (source / path).stat().st_mtime_ns for path in shards}
    run = json.dumps({"source": str(source), "shards": stamps}, sort_keys=True)
    if resume:
        if not marker.is_file() or marker.read_text(encoding="utf-8") != run:
            raise ValueError(f"No matching interrupted MAGI-2 conversion in {output}")
    else:
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise FileExistsError(f"Choose an empty output directory or resume an interrupted conversion: {output}")
        with marker.open("x", encoding="utf-8") as handle:
            handle.write(run)
    for component in COMPONENTS:
        (output / component).mkdir(exist_ok=True)

    jobs = []
    for path, header in shards.items():
        target = output / path
        if resume and target.is_file() and read_header(target) == header:
            print(f"Reusing {path}")
            continue
        jobs.append((path, header))
    return marker, jobs


def quantize(source, output, device, *, dry_run, resume):
    source = source.resolve()
    for name in REQUIRED_ASSETS:
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)

    indexes, shards = {}, {}
    for component in COMPONENTS:
        indexes[component], planned = plan_component(source, component)
        shards.update(planned)
    if dry_run:
        return

    devices = [f"cuda:{rank}" for rank in range(torch.cuda.device_count())] if device == "cuda" else [device]
    if not devices:
        raise ValueError("No CUDA devices are visible. Use --device cpu to convert on the CPU.")

    output = output.resolve()
    marker, jobs = prepare_output(source, output, shards, resume)
    devices = devices[: len(jobs)]
    if len(devices) == 1:
        quantize_shards(0, source, output, jobs, devices)
    elif devices:
        torch.multiprocessing.spawn(quantize_shards, args=(source, output, jobs, devices), nprocs=len(devices))

    copy_assets(source, output, shards)
    for component, index in indexes.items():
        (output / component / INDEX).write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    marker.unlink()
    print(f"Saved MAGI-2 FP8 to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Complete native MAGI-2 directory with base, text_encoder, vae, turbo_vae and ear_vae")
    parser.add_argument("--output", type=Path, help="New or empty model directory, required for conversion")
    parser.add_argument("--device", default="cuda", help="cuda for all visible GPUs (default), cuda:N for one GPU, or cpu")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Check source headers and report FP8 coverage and sizes without writing files")
    mode.add_argument("--resume", action="store_true", help="Reuse completed shards from an interrupted conversion of the same source")
    args = parser.parse_args()
    if not args.dry_run and not args.output:
        parser.error("--output is required unless --dry-run is used")
    quantize(args.source, args.output, args.device, dry_run=args.dry_run, resume=args.resume)
