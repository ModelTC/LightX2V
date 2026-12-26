# Copyright 2026 The LightX2V Team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Merge LoRA adapters into a floating-point base with matching keys. Use safetensors for all weights."""

import argparse
import os
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from lightx2v.common.checkpoint.lora import LoRALoader  # noqa: E402


def load_weights(source, device="cpu"):
    """Read one component, keeping the metadata shared by all its safetensors shards."""
    files = sorted(source.glob("*.safetensors")) if source.is_dir() else [source]
    weights = {}
    metadata = None
    for path in files:
        with safe_open(path, framework="pt", device=device) as shard:
            tags = shard.metadata() or {}
            metadata = tags if metadata is None else {k: v for k, v in metadata.items() if tags.get(k) == v}
            for key in shard.keys():
                if key in weights:
                    raise ValueError(f"Duplicate tensor {key} in {path}")
                weights[key] = shard.get_tensor(key)
    if not weights:
        raise ValueError(f"No weights in {source}")
    return weights, metadata


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Base .safetensors file or shard directory")
    parser.add_argument("--output", type=Path, required=True, help="New .safetensors file")
    parser.add_argument("--lora_path", type=Path, nargs="+", required=True, help="Adapter .safetensors files or shard directories in merge order")
    parser.add_argument("--lora_strength", type=float, nargs="+", default=[1.0], help="Strength, one value or one per adapter (default 1)")
    parser.add_argument("--device", default="cpu", help="Device for the base weights, e.g. cpu or cuda:0")
    args = parser.parse_args()
    for path in (args.source, *args.lora_path):
        if path.suffix != ".safetensors" and not path.is_dir():
            parser.error(f"Expected a .safetensors file or shard directory: {path}")
    if args.output.suffix != ".safetensors":
        parser.error("Use a .safetensors output file")
    if os.path.lexists(args.output):
        parser.error(f"Choose a new output file: {args.output}")

    strengths = args.lora_strength
    if len(strengths) == 1:
        strengths = strengths * len(args.lora_path)
    elif len(strengths) != len(args.lora_path):
        parser.error("--lora_strength needs one value or one per adapter")

    weights, metadata = load_weights(args.source, args.device)
    loader = LoRALoader(target_keys=weights.keys())
    for path, strength in zip(args.lora_path, strengths, strict=True):
        adapter, _ = load_weights(path)
        applied = loader.apply_lora(weights, adapter, strength=strength, raise_on_error=True)
        if not applied:
            raise ValueError(f"No LoRA weights applied from {path}")
        print(f"Applied {applied} updates from {path}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file(weights, args.output, metadata=metadata)
    print(f"Saved merged weights to {args.output}")


if __name__ == "__main__":
    main()
