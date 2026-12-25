# SPDX-License-Identifier: Apache-2.0
"""Quantize the three MAGI-2 VAE checkpoints to per-channel E4M3 on CPU.

The audio transformer linears use FP8 with dynamic per-token activation scales. The convolution weights use FP8
storage, with a single dequantization at load time for PyTorch convolution.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.convert.quant_magi2 import quantize  # noqa: E402

VAE_WEIGHTS = (
    "turbo_vae/model.safetensors",
    "ear_vae/pretrained_weight/ear_vae_44k.pyt",
    "vae/Wan2.2_VAE.pth",
)


def quantize_vae_weights(state: dict[str, torch.Tensor]) -> int:
    count = 0
    for key, tensor in list(state.items()):
        # Weight normalization represents a convolution by weight_v and weight_g.
        # The magnitude, input/output boundaries, small filters and norms stay FP32.
        if not key.endswith((".weight", ".weight_v")) or tensor.ndim < 2 or min(tensor.shape[:2]) < 64:
            continue
        if not tensor.is_floating_point() or tensor.dtype == torch.float8_e4m3fn or key + "_scale" in state:
            raise ValueError(f"Expected unquantized floating-point weight for {key}")
        # A transposed convolution stores its output channels on dimension 1.
        transposed = key.startswith("decoder.layers.") and key.endswith(".layers.1.weight_v") and len(key.split(".")) == 6
        axis = 1 if transposed else 0
        channels = tensor.movedim(axis, 0)
        matrix = channels.flatten(1).to(dtype=torch.float32, copy=True)
        quantized, scale = quantize(matrix, device="cpu")
        state[key] = quantized.view(channels.shape).movedim(0, axis).contiguous()
        scale_shape = [1] * tensor.ndim
        scale_shape[axis] = tensor.shape[axis]
        state[key + "_scale"] = scale.view(scale_shape)
        count += 1
    return count


def convert_vaes(model_path: Path, output_path: Path) -> None:
    for rel in VAE_WEIGHTS:
        source, target = model_path / rel, output_path / rel
        if not target.resolve().is_relative_to(output_path.resolve()):
            raise ValueError(f"Unsafe destination for {target}")
        if target.exists():
            raise FileExistsError(target)
        target.parent.mkdir(exist_ok=True, parents=True)
        is_safe = source.suffix == ".safetensors"
        state = load_file(source) if is_safe else torch.load(source, map_location="cpu", weights_only=True)
        count = quantize_vae_weights(state)
        if not count:
            raise ValueError(f"No compatible weights in {source}")
        tmp = target.with_suffix(target.suffix + ".tmp")
        if is_safe:
            save_file(state, tmp, metadata={"format": "pt"})
            shutil.copyfile(source.with_name("config.json"), target.with_name("config.json"))
        else:
            torch.save(state, tmp)
        tmp.replace(target)
        del state
        print(f"{rel} converted {count} tensors, {source.stat().st_size:,} to {target.stat().st_size:,} bytes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", required=True, type=Path)
    parser.add_argument("--output_path", required=True, type=Path)
    args = parser.parse_args()
    convert_vaes(args.model_path, args.output_path)
