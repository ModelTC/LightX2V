"""Quantize the native MiniMax-H3 video VAE decoder to FP8. Keep the encoder unchanged."""

import argparse
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from lightx2v.common.checkpoint.quantized import quantize_fp8_weight  # noqa: E402
from lightx2v.common.quantization import quantize_weight_per_channel  # noqa: E402
from tools.convert.quantize.quantize_minimax_h3_dit import FP8_F16_METADATA, MAIN_WEIGHTS  # noqa: E402


def quantize(source, output, linear_type, device):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output file: {output}")

    shards = sorted(source.glob("*.safetensors")) if source.is_dir() else [source]
    weights = {}
    for shard in shards:
        weights.update(load_file(shard))

    main = [key for key in weights if key.startswith("decoder.transformer_blocks.") and key.endswith(MAIN_WEIGHTS)]
    if not main or "decoder.proj_out.weight_scale" in weights:
        raise ValueError("Expected an unquantized native MiniMax-H3 video VAE.")

    # proj_in keeps its original precision. proj_out always uses standard FP8.
    fp8_f16_accum = linear_type == "fp8-f16-accum"
    for key in [*main, "decoder.proj_out.weight"]:
        tensor = weights[key].to(device)
        if fp8_f16_accum and key != "decoder.proj_out.weight":
            weight, scale = quantize_fp8_weight(tensor)
        else:
            weight, scale = quantize_weight_per_channel(tensor, torch.float8_e4m3fn)
        weights[key] = weight.cpu()
        weights[key + "_scale"] = scale.cpu()
        bias = key.removesuffix(".weight") + ".bias"
        weights[bias] = weights[bias].half()

    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(weights, output, metadata=FP8_F16_METADATA if fp8_f16_accum else None)
    print(f"Quantized {len(main)} decoder attention/FFN matrices to {linear_type} and proj_out to fp8 in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="One unquantized native MiniMax-H3 video VAE safetensors file or a directory containing only its shards")
    parser.add_argument("--output", type=Path, required=True, help="New .safetensors file")
    parser.add_argument("--linear_type", choices=["fp8", "fp8-f16-accum"], default="fp8", help="Standard FP8 (default) or FP8 with FP16 accumulation")
    parser.add_argument("--device", default="cpu", help="Device for each matrix, e.g. cpu or cuda:0")
    args = parser.parse_args()
    quantize(args.source, args.output, args.linear_type, args.device)
