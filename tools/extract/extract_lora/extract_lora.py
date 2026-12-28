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

"""Extract a LoRA from matching Linear weights in a base and a tuned checkpoint."""

import argparse
import sys
from pathlib import Path

import torch
from tqdm import tqdm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from lightx2v.utils.envs import DTYPE_MAP  # noqa: E402
from tools.extract.checkpoint_reader import ModelWeights  # noqa: E402
from tools.extract.lora_svd import check_output, check_rank_alpha, extract_layer, save_adapter, select_layers  # noqa: E402


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Base weights file or component directory")
    parser.add_argument("--target", type=Path, required=True, help="Tuned weights file or component directory")
    parser.add_argument("--output", type=Path, required=True, help="New .safetensors file")
    parser.add_argument("--layers", nargs="+", required=True, help="Module names or quoted globs without .weight")
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--alpha", type=float, help="Scaling numerator (default: requested rank)")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16", help="Saved factor dtype")
    parser.add_argument("--device", default="cpu", help="Device for FP32 SVD, e.g. cpu or cuda:0")
    args = parser.parse_args()
    alpha = args.rank if args.alpha is None else args.alpha
    check_output(args.output)
    check_rank_alpha(args.rank, alpha)
    source, target = ModelWeights(args.source), ModelWeights(args.target)
    matrices = {key.removesuffix(".weight"): shape for key, shape in source.shapes.items() if key.endswith(".weight") and len(shape) == 2}
    layers = select_layers(matrices, args.layers)
    for name in layers:
        shape = target.shapes.get(f"{name}.weight")
        if shape != matrices[name]:
            raise ValueError(f"Missing or incompatible target {name}.weight: expected {matrices[name]}, found {shape}")

    factors = {}
    for name in tqdm(layers, desc="Extracting LoRA", unit="layer"):
        factors.update(extract_layer(source, target, name, args.rank, alpha, args.device))
    if not factors:
        raise ValueError("All selected layers are unchanged")
    print(f"Selected {len(layers)} layers, skipped {len(layers) - len(factors) // 3} unchanged")
    save_adapter(args.output, factors, DTYPE_MAP[args.dtype])


if __name__ == "__main__":
    main()
