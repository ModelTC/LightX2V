"""Quantize native Wan2.1 DiT attention and FFN weights. Other tensors keep their original dtype."""

import argparse
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from lightx2v.common.quantization import quantize_weight_per_channel  # noqa: E402

DTYPES = {"fp8": torch.float8_e4m3fn, "int8": torch.int8}


def quantize(source, output, linear_type, device):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output file: {output}")

    dtype = DTYPES[linear_type]
    shards = sorted(source.glob("*.safetensors")) if source.is_dir() else [source]
    weights = {}
    count = 0
    for shard in shards:
        for key, tensor in load_file(shard).items():
            # In native Wan2.1 blocks, linear weights are matrices and norm weights are vectors.
            if key.startswith("blocks.") and key.endswith(".weight") and tensor.ndim == 2:
                weight, scale = quantize_weight_per_channel(tensor.to(device), dtype)
                weights[key] = weight.cpu()
                weights[key + "_scale"] = scale.cpu()
                count += 1
            else:
                weights[key] = tensor

    if not count:
        raise ValueError("No native Wan2.1 linears found. Check for blocks.0.self_attn.q.weight in the source.")
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(weights, output)
    print(f"Quantized {count} matrices to {linear_type} in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="One unquantized native Wan2.1 DiT safetensors file or a directory containing only its shards")
    parser.add_argument("--output", type=Path, required=True, help="New .safetensors file")
    parser.add_argument("--linear_type", choices=DTYPES, default="fp8", help="FP8 (default) or INT8")
    parser.add_argument("--device", default="cpu", help="Device for each matrix, e.g. cpu or cuda:0")
    args = parser.parse_args()
    quantize(args.source, args.output, args.linear_type, args.device)
