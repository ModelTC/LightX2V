"""Export MiniMax-H3's first 50 Qwen3-VL language layers with FP8 projections and BF16 embeddings and norms."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from lightx2v.common.quantization import quantize_weight_per_channel  # noqa: E402

PROJECTIONS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
NORMS = ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm")


def quantize(source, output, device):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output file: {output}")

    layers = [f"model.language_model.layers.{index}" for index in range(50)]
    linears = {f"{layer}.{name}.weight" for layer in layers for name in PROJECTIONS}
    required = linears | {f"{layer}.{name}.weight" for layer in layers for name in NORMS}
    required.add("model.language_model.embed_tokens.weight")

    # Read only the shards and tensors used by the H3 text encoder.
    weight_map = json.loads((source / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    by_shard = defaultdict(list)
    for key in sorted(required):
        by_shard[weight_map[key]].append(key)

    weights = {}
    for shard, keys in by_shard.items():
        with safe_open(source / shard, framework="pt", device="cpu") as checkpoint:
            for key in keys:
                tensor = checkpoint.get_tensor(key)
                if tensor.dtype != torch.bfloat16:
                    raise ValueError(f"Expected BF16 text encoder weights, got {tensor.dtype} for {key}")
                if key in linears:
                    weight, scale = quantize_weight_per_channel(tensor.to(device), torch.float8_e4m3fn)
                    weights[key] = weight.cpu()
                    weights[key + "_scale"] = scale.cpu()
                else:
                    weights[key] = tensor

    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"format": "pt", "model": "MiniMax-H3 text encoder prefix (layers 0-49)", "quantization": "fp8"}
    save_file(weights, output, metadata=metadata)
    print(f"Quantized {len(linears)} text encoder matrices to fp8 in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="MiniMax-H3 BF16 text_encoder directory containing model.safetensors.index.json")
    parser.add_argument("--output", type=Path, required=True, help="New .safetensors file")
    parser.add_argument("--device", default="cpu", help="Device for each matrix, e.g. cpu or cuda:0")
    args = parser.parse_args()
    quantize(args.source, args.output, args.device)
