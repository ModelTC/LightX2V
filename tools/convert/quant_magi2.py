# SPDX-License-Identifier: Apache-2.0
"""Convert the official MAGI-2 DiT and Qwen shards to E4M3, optionally using NVFP4 routed experts.

Run with python or torchrun on one node. Each worker owns disjoint shards.
The source checkpoint and the FP32-sensitive projections are left untouched.
"""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from lightx2v.utils.fp8_f16_accum_checkpoint import ACTIVATION_QMAX, WEIGHT_QMAX

FP8 = torch.float8_e4m3fn
INDEX = "model.safetensors.index.json"


def quantizable(component, name, weight):
    if component == "base":
        if name.endswith((".moe_mlp.W_gate_up", ".moe_mlp.W_down")):
            return True
        return name.startswith("block.layers.") and name.endswith(".weight") and weight.ndim == 2 and weight.dtype == torch.bfloat16
    return (
        name.startswith(("model.language_model.layers.", "model.visual.blocks.", "model.visual.merger."))
        and name.endswith(".weight")
        and not name.endswith((".linear_attn.in_proj_a.weight", ".linear_attn.in_proj_b.weight"))
        and weight.ndim == 2
    )


def quantize(weight, device, limit):
    # Same symmetric per-channel range as FloatQuantizer("e4m3", True, "per_channel").
    # Bound temporary FP32 storage even for [4096,4096,512] expert tensors.
    flat = weight.view(-1, weight.shape[-1])
    out = torch.empty_like(flat, dtype=FP8)
    scales = torch.empty((flat.size(0), 1), dtype=torch.float32)
    chunk_rows = max(1, 2**27 // flat.size(1))
    for start in range(0, flat.size(0), chunk_rows):
        end = min(start + chunk_rows, flat.size(0))
        part = flat[start:end].to(device).float()
        scale = part.abs().amax(dim=-1, keepdim=True).clamp_min_(1e-5).div_(limit)
        if not torch.isfinite(scale).all():
            raise ValueError("Non-finite weights encountered")
        out[start:end].copy_(part.div_(scale).clamp_(-limit, limit).to(FP8))
        scales[start:end].copy_(scale)
    return out.view_as(weight), scales.view(*weight.shape[:-1], 1)


def quantize_experts(weight, device):
    from lightx2v.common.ops.mm.nvfp4_grouped import quantize as pack

    k = weight.size(-1)
    out = torch.empty((*weight.shape[:-1], k // 2), dtype=torch.uint8)
    scales = torch.empty((*weight.shape[:-1], k // 16), dtype=FP8)
    chunk = max(1, 2**28 // weight[0].numel())
    for start in range(0, len(weight), chunk):
        rows = slice(start, start + chunk)
        q, sf = pack(weight[rows].to(device))
        out[rows].copy_(q)
        scales[rows].copy_(sf)
    return out, scales


def convert_shard(component, src, dst, device, profile):
    limit = profile.get("weight_qmax", torch.finfo(FP8).max)
    state = {}
    with safe_open(src, framework="pt") as f:
        metadata = f.metadata() or {}
        for key in f.keys():
            weight = f.get_tensor(key)
            if quantizable(component, key, weight):
                if profile["expert_scheme"] == "nvfp4" and weight.ndim == 3:
                    state[key], state[key + "_scale"] = quantize_experts(weight, device)
                else:
                    state[key], state[key + "_scale"] = quantize(weight, device, limit)
            else:
                state[key] = weight
    tmp = dst.with_suffix(".tmp")
    save_file(state, tmp, metadata={**metadata, **{k: str(v) for k, v in profile.items()}})
    tmp.replace(dst)


def write_index(src, dst, shards, profile):
    index = json.loads((src / INDEX).read_text())
    keys = {}
    total = 0
    for name in shards:
        with safe_open(dst / name, framework="pt") as f:
            meta = {"expert_scheme": "fp8", **(f.metadata() or {})}
            if any(meta.get(k) != str(v) for k, v in profile.items()):
                raise ValueError(f"Unrecognized shard: {name}")
            for key in f.keys():
                tensor = f.get_tensor(key)
                total += tensor.nbytes
                keys[key] = name
    if not index["weight_map"].items() <= keys.items():
        raise ValueError("Missing or misplaced weight in output")
    index["weight_map"] = keys
    index.setdefault("metadata", {}).update(total_size=total, **profile)
    tmp = dst / (INDEX + ".tmp")
    tmp.write_text(json.dumps(index, indent=2) + "\n")
    tmp.replace(dst / INDEX)
    print(f"{dst}: {total / 2**30:.3f} GiB, {sum(k.endswith('_scale') for k in keys)} quantized matrices", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", required=True, type=Path)
    parser.add_argument("--output_path", required=True, type=Path)
    parser.add_argument("--components", nargs="+", default=["text_encoder", "base"], choices=["base", "text_encoder"])
    parser.add_argument("--scheme", choices=("fp8-triton", "fp8-f16-accum", "fp8-sgl"), default="fp8-triton")
    parser.add_argument("--experts", choices=["fp8", "nvfp4"], default="fp8")
    existing = parser.add_mutually_exclusive_group()
    existing.add_argument("--overwrite", action="store_true", help="Replace existing output shards atomically")
    existing.add_argument("--resume", action="store_true", help="Reuse completed shards from the same conversion")
    args = parser.parse_args()
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    if world > 1:
        torch.distributed.init_process_group("gloo")
    if args.output_path.resolve().is_relative_to(args.model_path.resolve()) or args.model_path.resolve().is_relative_to(args.output_path.resolve()):
        raise ValueError("Choose separate model and output directories")
    args.output_path.mkdir(exist_ok=True, parents=True)
    if rank == 0:
        for name in ("README.md", "LICENSE", ".gitattributes"):
            if (args.model_path / name).is_file():
                if not (args.output_path / name).exists():
                    shutil.copyfile(args.model_path / name, args.output_path / name)
    for component in args.components:
        profile = dict(quant_scheme=args.scheme, expert_scheme=args.experts if component == "base" else "fp8")
        if args.scheme == "fp8-f16-accum":
            profile.update(weight_qmax=WEIGHT_QMAX, activation_qmax=ACTIVATION_QMAX)
        src, dst = args.model_path / component, args.output_path / component
        if dst.is_symlink() or src.resolve() == dst.resolve():
            raise ValueError(f"Unsafe output path: {dst}")
        dst.mkdir(exist_ok=True)
        index = json.loads((src / INDEX).read_text())
        shards = sorted(set(index["weight_map"].values()))
        if rank == 0:
            for path in src.iterdir():
                if path.is_file() and path.name != INDEX and path.name not in shards and not (dst / path.name).exists():
                    shutil.copyfile(path, dst / path.name)
        for name in shards[rank::world]:
            if not args.overwrite and (dst / name).exists():
                if args.resume:
                    continue
                raise FileExistsError(dst / name)
            start = time.perf_counter()
            convert_shard(component, src / name, dst / name, device, profile)
            print(f"rank {rank}: {component}/{name} in {time.perf_counter() - start:.1f}s", flush=True)
        if world > 1:
            torch.distributed.barrier()
        if rank == 0:
            write_index(src, dst, shards, profile)
    if world > 1:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
