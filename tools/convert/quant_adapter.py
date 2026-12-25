import argparse
import sys
from pathlib import Path

import safetensors
import torch
from safetensors.torch import save_file

PROJECT_ROOT = Path(__file__).parents[2]
sys.path.append(str(PROJECT_ROOT))

from lightx2v.utils.quant_utils import quantize_weight_per_channel  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Quantize audio adapter model to FP8")
    parser.add_argument(
        "--model_path",
        type=Path,
        default=PROJECT_ROOT / "models" / "SekoTalk-Distill" / "audio_adapter_model.safetensors",
        help="Path to input model file",
    )
    parser.add_argument(
        "--output_path",
        type=Path,
        default=PROJECT_ROOT / "models" / "SekoTalk-Distill-fp8" / "audio_adapter_model_fp8.safetensors",
        help="Path to output quantized model file",
    )
    args = parser.parse_args()

    if args.output_path.exists() and args.output_path.samefile(args.model_path):
        parser.error(f"Refusing to overwrite the input model: {args.output_path}")
    args.output_path.parent.mkdir(parents=True, exist_ok=True)

    state_dict = {}
    with safetensors.safe_open(args.model_path, framework="pt", device="cpu") as f:
        for key in f.keys():
            state_dict[key] = f.get_tensor(key)

    new_state_dict = {}

    for key in state_dict.keys():
        if key.startswith("ca") and ".to" in key and "weight" in key:
            print(f"Converting {key} to FP8, dtype: {state_dict[key].dtype}")

            weight, weight_scale = quantize_weight_per_channel(state_dict[key].cuda(), torch.float8_e4m3fn)
            new_state_dict[key] = weight.cpu()
            new_state_dict[key + "_scale"] = weight_scale.cpu()
        else:
            # 不匹配的权重转换为BF16
            print(f"Converting {key} to BF16, dtype: {state_dict[key].dtype}")
            new_state_dict[key] = state_dict[key].to(torch.bfloat16)

    save_file(new_state_dict, args.output_path)
    print(f"Quantized model saved to: {args.output_path}")


if __name__ == "__main__":
    main()
