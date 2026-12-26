"""Rename Wan2.1 DiT weights from Diffusers to LightX2V, or back with --reverse."""

import argparse
from pathlib import Path

from safetensors.torch import load_file, save_file

# Keys outside transformer blocks. The patch embedding already has the same name.
MODEL_NAMES = {
    "patch_embedding": "patch_embedding",
    "condition_embedder.time_embedder.linear_1": "time_embedding.0",
    "condition_embedder.time_embedder.linear_2": "time_embedding.2",
    "condition_embedder.time_proj": "time_projection.1",
    "condition_embedder.text_embedder.linear_1": "text_embedding.0",
    "condition_embedder.text_embedder.linear_2": "text_embedding.2",
    "condition_embedder.image_embedder.norm1": "img_emb.proj.0",
    "condition_embedder.image_embedder.ff.net.0.proj": "img_emb.proj.1",
    "condition_embedder.image_embedder.ff.net.2": "img_emb.proj.3",
    "condition_embedder.image_embedder.norm2": "img_emb.proj.4",
    "scale_shift_table": "head.modulation",
    "proj_out": "head.head",
}

# Names relative to blocks.<index>. Diffusers norm2 precedes cross-attention.
BLOCK_NAMES = {
    "scale_shift_table": "modulation",
    "attn1.to_q": "self_attn.q",
    "attn1.to_k": "self_attn.k",
    "attn1.to_v": "self_attn.v",
    "attn1.to_out.0": "self_attn.o",
    "attn1.norm_q": "self_attn.norm_q",
    "attn1.norm_k": "self_attn.norm_k",
    "norm2": "norm3",
    "attn2.to_q": "cross_attn.q",
    "attn2.to_k": "cross_attn.k",
    "attn2.to_v": "cross_attn.v",
    "attn2.to_out.0": "cross_attn.o",
    "attn2.norm_q": "cross_attn.norm_q",
    "attn2.norm_k": "cross_attn.norm_k",
    "attn2.add_k_proj": "cross_attn.k_img",
    "attn2.add_v_proj": "cross_attn.v_img",
    "attn2.norm_added_k": "cross_attn.norm_k_img",
    "ffn.net.0.proj": "ffn.0",
    "ffn.net.2": "ffn.2",
}


def rename_key(key, reverse=False):
    prefix = ""
    name = key
    names = MODEL_NAMES
    if key.startswith("blocks."):
        _, index, name = key.split(".", 2)
        prefix = f"blocks.{index}."
        names = BLOCK_NAMES

    # Match a complete module name and keep suffixes such as .weight and .bias.
    for source, target in names.items():
        if reverse:
            source, target = target, source
        if name == source or name.startswith(source + "."):
            return prefix + target + name.removeprefix(source)
    raise KeyError(f"Unknown Wan2.1 DiT key: {key}")


def convert(source, output, reverse=False):
    if output.exists():
        raise FileExistsError(f"Choose a new output file: {output}")
    shards = sorted(source.glob("*.safetensors")) if source.is_dir() else [source]
    if not shards:
        raise FileNotFoundError(f"No safetensors shards in {source}")

    weights = {}
    for shard in shards:
        for key, tensor in load_file(shard, device="cpu").items():
            new_key = rename_key(key, reverse)
            if new_key in weights:
                raise ValueError(f"Duplicate key {new_key} in {shard}")
            weights[new_key] = tensor

    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(weights, output)
    print(f"Saved {len(weights)} tensors to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="One DiT .safetensors file or its shard directory")
    parser.add_argument("--output", type=Path, required=True, help="New .safetensors file")
    parser.add_argument("--reverse", action="store_true", help="Rename LightX2V keys to Diffusers keys")
    args = parser.parse_args()
    convert(args.source, args.output, args.reverse)
