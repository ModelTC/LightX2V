"""Quantize native MiniMax-H3 DiT attention, FFN and AdaLN weights. Other tensors keep their original dtype."""

import argparse
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from lightx2v.common.checkpoint.quantized import H3_QUANTIZATION_PROFILE, fp8_checkpoint_metadata, quantize_fp8_weight  # noqa: E402
from lightx2v.common.quantization import quantize_int8_convrot, quantize_weight_per_channel  # noqa: E402
from lightx2v.models.networks.minimax_h3 import H3_PROJECTION_SUFFIXES  # noqa: E402

DTYPES = {"fp8": torch.float8_e4m3fn, "fp8-f16-accum": torch.float8_e4m3fn, "int8": torch.int8}
FP8_F16_METADATA = {"format": "pt", **fp8_checkpoint_metadata(H3_QUANTIZATION_PROFILE)}
# Native checkpoints store Q, K and V separately. Fusion happens at runtime.
MAIN_WEIGHTS = tuple(f"{suffix}.weight" for suffix in H3_PROJECTION_SUFFIXES if suffix != ".attn.to_qkv")
LINEAR_WEIGHTS = (*MAIN_WEIGHTS, ".adaln_proj.linear.weight")


def quantize(source, output, linear_type, device):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output file: {output}")

    fp8_f16_accum = linear_type == "fp8-f16-accum"
    shards = sorted(source.glob("*.safetensors")) if source.is_dir() else [source]
    weights = {}
    main_count = adaln_count = 0
    for shard in shards:
        for key, tensor in load_file(shard).items():
            if not (key.startswith("transformer_blocks.") and key.endswith(LINEAR_WEIGHTS)):
                weights[key] = tensor
                continue

            is_main = key.endswith(MAIN_WEIGHTS)
            if is_main:
                main_count += 1
            else:
                adaln_count += 1

            tensor = tensor.to(device)
            if linear_type == "int8-convrot":
                weight, scale, group_size = quantize_int8_convrot(tensor)
                weights[key.removesuffix(".weight") + ".convrot_groupsize"] = group_size.cpu()
            elif fp8_f16_accum and is_main:
                weight, scale = quantize_fp8_weight(tensor)
            else:
                weight, scale = quantize_weight_per_channel(tensor, DTYPES[linear_type])
            weights[key] = weight.cpu()
            weights[key + "_scale"] = scale.cpu()

    count = main_count + adaln_count
    if not count:
        raise ValueError("No native MiniMax-H3 linears found. Check for transformer_blocks.0.attn.to_q.weight in the source.")
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(weights, output, metadata=FP8_F16_METADATA if fp8_f16_accum else None)
    print(f"Quantized {count} matrices to {linear_type} ({main_count} attention/FFN, {adaln_count} AdaLN) in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="One unquantized native MiniMax-H3 DiT safetensors file or a directory containing only its shards")
    parser.add_argument("--output", type=Path, required=True, help="New .safetensors file")
    parser.add_argument("--linear_type", choices=[*DTYPES, "int8-convrot"], default="fp8", help="Standard FP8 (default), FP8 with FP16 accumulation, INT8 or INT8 ConvRot")
    parser.add_argument("--device", default="cpu", help="Device for each matrix, e.g. cpu or cuda:0")
    args = parser.parse_args()
    quantize(args.source, args.output, args.linear_type, args.device)
