"""Export tensor names, shapes and dtypes for dummy_model without loading tensor data."""

import argparse
import json
from pathlib import Path

from safetensors import safe_open, serialize


def read_tensor_meta(path):
    tensors = {}
    with safe_open(path, framework="np") as checkpoint:
        if (checkpoint.metadata() or {}).get("_is_dummy_meta") == "true":
            raise ValueError(f"Already exported as dummy metadata: {path}")
        for key in checkpoint.keys():
            view = checkpoint.get_slice(key)
            tensors[key] = {"shape": view.get_shape(), "dtype": view.get_dtype()}
    return tensors


def export_dummy_meta(source, output):
    if source.is_dir():
        files = [(path, output / path.name) for path in sorted(source.glob("*.safetensors")) if path.is_file()]
    else:
        files = [(source, output)]

    # Prepare all shards before writing so an invalid input or a name collision leaves no partial export.
    exports = {}
    for path, target in files:
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Refusing to overwrite {target}")
        tensors = read_tensor_meta(path)
        if tensors:
            metadata = {"_is_dummy_meta": "true", "_tensor_meta": json.dumps(tensors)}
            exports[target] = serialize({}, metadata=metadata)

    if not exports:
        raise ValueError(f"No tensor payload to describe in {source}")
    for target, data in exports.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as file:
            file.write(data)
    print(f"Saved dummy metadata to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="One safetensors file or a directory of shards")
    parser.add_argument("--output", type=Path, required=True, help="New safetensors file or separate directory for the exported shards")
    args = parser.parse_args()
    export_dummy_meta(args.source, args.output)
