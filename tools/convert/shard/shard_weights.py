"""Split a DiT safetensors checkpoint by transformer block for LightX2V lazy loading."""

import argparse
from contextlib import ExitStack
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file


def block_filename(key):
    if key.startswith(("blocks.", "transformer_blocks.")):
        index = key.split(".")[1]
        return f"block_{index}.safetensors"

    return "non_block.safetensors"


def split_by_block(source, output):
    if output.suffix in (".safetensors", ".pth", ".pt") or any(output.glob("*.safetensors")) or any(output.glob("*.index.json")):
        raise ValueError("Choose an output directory without existing weights or indexes")

    files = sorted(source.glob("*.safetensors")) if source.is_dir() else [source]
    # The lazy loader always opens non_block.safetensors at startup.
    groups = {"non_block.safetensors": {}}
    metadata = None
    with ExitStack() as stack:
        # A single block can span several source shards. Group keys before reading tensors.
        for path in files:
            reader = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
            tags = reader.metadata() or {}
            metadata = tags if metadata is None else {k: v for k, v in metadata.items() if tags.get(k) == v}
            for key in reader.keys():
                entries = groups.setdefault(block_filename(key), {})
                if key in entries:
                    raise ValueError(f"Duplicate tensor {key} in {path}")
                entries[key] = reader

        if len(groups) == 1:
            raise ValueError(f"No transformer blocks found in {source}")
        output.mkdir(parents=True, exist_ok=True)
        for name, entries in groups.items():
            tensors = {key: reader.get_tensor(key) for key, reader in entries.items()}
            save_file(tensors, output / name, metadata=metadata or None)
            del tensors

    print(f"Saved {len(groups) - 1} blocks and non_block.safetensors to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="One DiT safetensors file or its shard directory")
    parser.add_argument("--output", type=Path, required=True, help="Directory for block_N.safetensors and non_block.safetensors")
    args = parser.parse_args()
    split_by_block(args.source, args.output)
