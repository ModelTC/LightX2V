"""Prepare a pruned hybrid or full Singularity V3 BF16 checkpoint and its AdaLN cache."""

import argparse
import fcntl
import json
import math
import struct
from collections import defaultdict
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open

from lightx2v.common.offload.checkpoint_metadata import read_checkpoint_json, read_safetensors_header
from lightx2v.models.networks.minimax_h3 import EDIT_MODELS
from lightx2v.utils.set_config import build_startup_config

_PROJECTION_NAMES = {
    "proj_in": "video_patch_proj",
    "audio_proj_in": "audio_patch_proj",
    "proj_out": "final_layer.video_out",
    "audio_proj_out": "final_layer.audio_out",
    "context_embedder": "condition_proj",
    "norm_out.norm": "final_layer.norm",
    "norm_out.linear": "final_layer.adaln_proj.linear",
    "time_embedder.linear_1": "time_embedder.proj_in",
    "time_embedder.linear_2": "time_embedder.proj_out",
}
_NESTED_NAMES = {
    "token_refiner.refiner_blocks.": "token_refiner.blocks.",
    "transformer_blocks.": "blocks.",
    ".attn.to_out.0.": ".attn.out_proj.",
    ".attn.norm_q.": ".attn.q_norm.",
    ".attn.norm_k.": ".attn.k_norm.",
    ".ff.net.0.proj.": ".mlp.fc1.",
    ".ff.net.2.": ".mlp.fc2.",
    **{f".attn.to_{axis}.": ".attn.qkv_proj." for axis in "qkv"},
}
_DTYPES = {"F32": torch.float32, "BF16": torch.bfloat16}


def _hybrid_key(key):
    for native, packed in _PROJECTION_NAMES.items():
        if key.startswith(native + "."):
            return packed + key[len(native) :]
    for native, packed in _NESTED_NAMES.items():
        key = key.replace(native, packed)
    return key


@lru_cache(maxsize=None)
def _convrot_matrix(group, device):
    if group < 4 or 4 ** round(math.log(group, 4)) != group:
        raise ValueError(f"Unsupported ConvRot group size {group}")
    seed = torch.ones(4, 4, dtype=torch.float32, device=device) - 2 * torch.eye(4, dtype=torch.float32, device=device).flip(1)
    matrix = seed
    while len(matrix) < group:
        matrix = torch.kron(matrix, seed)
    return matrix / math.sqrt(group)


def _load_hybrid_weight(hybrid, key, device):
    weight = hybrid.get_tensor(key).to(device)
    if weight.dtype != torch.int8:
        return weight
    prefix = key.removesuffix(".weight")
    quant = json.loads(bytes(hybrid.get_tensor(prefix + ".comfy_quant").tolist()))
    if quant.get("format") != "int8_tensorwise" or not quant.get("convrot"):
        raise ValueError(f"Unsupported hybrid weight format for {key}: {quant}")
    group = quant["convrot_groupsize"]
    scale = hybrid.get_tensor(prefix + ".weight_scale").to(device)
    # The normalized regular Hadamard matrix is its own inverse.
    rotated = (weight.float() * scale).reshape(weight.shape[0], -1, group)
    return (rotated @ _convrot_matrix(group, device).T).reshape(weight.shape)


def _native_parts(key, names, weight):
    if key.endswith(".attn.qkv_proj.weight"):
        qkv = dict(zip("qkv", weight.chunk(3, dim=0)))
        return {name: qkv[name.rsplit(".", 2)[1][-1]] for name in names}
    if key.endswith(".mlp.fc1.weight"):
        gate, value = weight.chunk(2, dim=0)
        weight = torch.cat((value, gate), dim=0)
    (name,) = names
    return {name: weight}


def _checkpoint_layout(transformer, *, pruned):
    (index,) = transformer.glob("*.safetensors.index.json")
    weights = read_checkpoint_json(index)["weight_map"]
    shard_headers = {shard: read_safetensors_header(transformer / shard) for shard in set(weights.values())}
    groups = defaultdict(list)
    for name in weights:
        if pruned and (name.startswith(("time_embedder.", "norm_out.linear.")) or ".adaln_proj." in name):
            continue
        groups[_hybrid_key(name)].append(name)
    header = {}
    offset = 0
    for names in groups.values():
        for name in sorted(names):
            desc = shard_headers[weights[name]][name]
            dtype, shape = desc["dtype"], desc["shape"]
            end = offset + math.prod(shape) * _DTYPES[dtype].itemsize
            header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}
            offset = end
    return groups, header


@torch.inference_mode()
def prepare_checkpoint(transformer, hybrid_path, adapters, destination, device):
    """Stream the native checkpoint with FP32 merge accumulation and one final cast."""
    if destination.resolve() == hybrid_path.resolve():
        raise ValueError("dit_original_ckpt must be different from hybrid_checkpoint")
    source = read_safetensors_header(hybrid_path)
    pruned = "adaln_t_table" in source
    namespace = "" if pruned else "model.diffusion_model."
    if not pruned and source.get(namespace + "blocks.0.attn.qkv_proj.weight", {}).get("dtype") != "BF16":
        raise ValueError("Expected a pruned H3 hybrid or a full Singularity V3 BF16 checkpoint")
    groups, header = _checkpoint_layout(transformer, pruned=pruned)
    header["__metadata__"] = {
        "format": "pt",
        "original": hybrid_path.name,
        "quantization": "dequantized ConvRot; BF16 linear weights" if pruned else "BF16",
        "lora": repr([(path.name, strength) for path, strength in adapters]),
    }
    serialized = json.dumps(header, separators=(",", ":")).encode()
    serialized += b" " * (-len(serialized) % 8)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{destination.name}.", dir=destination.parent) as folder:
        stage = Path(folder) / destination.name
        with stage.open("wb") as buffer, ExitStack() as stack:
            hybrid = stack.enter_context(safe_open(hybrid_path, framework="pt", device="cpu"))
            lorapairs = []
            for path, strength in adapters:
                adapter = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
                keys = set(adapter.keys())
                remaining = {k.removesuffix(".lora_A.weight") for k in keys if k.endswith(".lora_A.weight")}
                if not remaining:
                    raise ValueError(f"No ComfyUI LoRA pairs in {path}")
                lorapairs.append((adapter, keys, remaining, strength))
            buffer.write(struct.pack("<Q", len(serialized)))
            buffer.write(serialized)
            for key, names in groups.items():
                weight = _load_hybrid_weight(hybrid, namespace + key, device)
                prefix = "diffusion_model." + key.removesuffix(".weight")
                if key.endswith(".weight"):
                    for adapter, keys, remaining, strength in lorapairs:
                        if prefix in remaining:
                            down = adapter.get_tensor(prefix + ".lora_A.weight").to(device=device, dtype=torch.float32)
                            up = adapter.get_tensor(prefix + ".lora_B.weight").to(device=device, dtype=torch.float32)
                            alpha_key = prefix + ".alpha"
                            scale = adapter.get_tensor(alpha_key).item() / down.shape[0] if alpha_key in keys else 1.0
                            weight = weight.float().addmm_(up, down, alpha=strength * scale)
                            remaining.remove(prefix)
                parts = _native_parts(key, names, weight)
                for name in sorted(names):
                    tensor = parts[name].to(device="cpu", dtype=_DTYPES[header[name]["dtype"]]).contiguous()
                    if list(tensor.shape) != header[name]["shape"]:
                        raise ValueError(f"Shape mismatch after converting {name}")
                    buffer.write(memoryview(tensor.view(torch.uint8).numpy()).cast("B"))
            unmatched = sorted(set().union(*(remaining for _, _, remaining, _ in lorapairs)))
            if unmatched:
                raise ValueError(f"Unapplied adapter layers: {unmatched[:10]}")
        stage.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", type=Path, required=True)
    parser.add_argument("--config_json", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true", help="Rebuild the merged checkpoint from the current recipe")
    args = parser.parse_args()
    config = read_checkpoint_json(args.config_json)
    if config.get("model_cls") not in ("minimax_h3", *EDIT_MODELS) or config.get("model_variant") != "ref2av":
        parser.error("Choose a MiniMax-H3 Ref2AV or video editing preset")
    if not config.get("hybrid_checkpoint") or not config.get("dit_original_ckpt"):
        parser.error("Specify hybrid_checkpoint and dit_original_ckpt in the preset")

    from lightx2v.models.networks.minimax_h3.adaln_cache import _validate_cache, resolve_adaln_cache
    from tools.cache_minimax_h3_adaln.builder import build_persistent_adaln_cache

    model_path = args.model_path.expanduser().resolve()
    destination = model_path / config["dit_original_ckpt"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.overwrite or not destination.is_file():
            adapters = [(model_path / entry["path"], float(entry["strength"])) for entry in config["premerged_loras"]]
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            prepare_checkpoint(model_path / "transformer_ref", model_path / config["hybrid_checkpoint"], adapters, destination, device)
            print(f"Prepared {destination}", flush=True)
        inference_config = build_startup_config(dict(model_cls=config["model_cls"], task="ref2av", model_path=str(model_path), config_json=str(args.config_json)))
        cache, spec = resolve_adaln_cache(inference_config)
        if _validate_cache(cache, spec):
            print(f"Using AdaLN cache {cache}", flush=True)
        else:
            build_persistent_adaln_cache(inference_config, overwrite=cache.exists())


if __name__ == "__main__":
    main()
