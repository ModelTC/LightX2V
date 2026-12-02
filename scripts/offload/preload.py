"""Start the existing CPU weight store using the worker's deployment config."""

import argparse
import os
from pathlib import Path

import torch
from loguru import logger

from lightx2v.common.offload.cpu_weight_store import serve
from lightx2v.utils.envs import DTYPE_MAP, GET_DTYPE
from lightx2v.utils.model_paths import find_torch_model_path
from lightx2v.utils.set_config import build_startup_config


def checkpoint_files(path):
    path = Path(path)
    if path.is_file():
        return [path]
    files = sorted(path.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No checkpoint shards found at {path}")
    return files


def preload_files(config):
    root = Path(config["model_path"])
    layouts = {}
    if config["model_cls"] == "minimax_h3":
        from lightx2v.models.networks.minimax_h3.shared_block_weights import dit_store_layout
        from lightx2v.models.video_encoders.hf.minimax_h3.video_vae import MiniMaxH3VideoVAE

        dit = Path(config["dit_original_ckpt"])
        fused = config.get("use_fused_qkv", False)
        files = [dit] if fused else checkpoint_files(dit)
        layouts.update(dict.fromkeys(files, dit_store_layout(fused)))
        vae_layout = MiniMaxH3VideoVAE.store_layout(root / "vae", DTYPE_MAP[config.get("vae_sensitive_layer_dtype", "fp32")], config.get("vae_encoder_conv_mode", "torch"))
        vae_files = checkpoint_files(root / "vae")
        layouts.update(dict.fromkeys(vae_files, vae_layout))
        files.extend(vae_files)
        files.extend(checkpoint_files(config.get("text_encoder_path", root / "text_encoder")))
        files.extend(checkpoint_files(root / "audio_vae"))
        if config.get("use_adaln_cache"):
            from lightx2v.models.networks.minimax_h3.adaln_cache import resolve_adaln_cache

            cache_dir, _ = resolve_adaln_cache(config)
            cache = cache_dir / "adaln_cache.safetensors"
            if not cache.is_file() or not (cache_dir / "manifest.json").is_file():
                raise FileNotFoundError(f"Generate the matching H3 AdaLN cache first. Expected {cache} and its manifest.json")
            files.append(cache)
        return files, None, layouts

    # T5 always attaches BF16 tensors, and serve publishes one dtype for all Wan files.
    vae_dtype = config.get("vae_weight_dtype") or config.get("vae_dtype") or "bf16"
    if GET_DTYPE() != torch.bfloat16 or DTYPE_MAP[vae_dtype] != torch.bfloat16:
        raise ValueError("Wan preload requires BF16 DiT, T5 and VAE weights")
    dit = config.get("dit_original_ckpt") or config.get("transformer_model_path")
    if config["model_cls"] == "wan2.2_moe" and not dit:
        files = []
        for noise in ("high_noise", "low_noise"):
            files.extend(checkpoint_files(config.get(f"{noise}_original_ckpt") or root / f"{noise}_model"))
    else:
        files = checkpoint_files(dit or root)
    files.append(Path(find_torch_model_path(config, "t5_original_ckpt", "models_t5_umt5-xxl-enc-bf16.pth")))
    files.append(Path(find_torch_model_path(config, "vae_path", config.get("vae_name", "Wan2.1_VAE.pth"))))
    from lightx2v.models.video_encoders.hf.wan.checkpoint import wan_vae_store_layout

    layouts[files[-1]] = wan_vae_store_layout()
    return files, torch.bfloat16, layouts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_cls", required=True, choices=("wan2.1", "wan2.2_moe", "minimax_h3"))
    parser.add_argument("--task", choices=("t2v", "i2v"))
    parser.add_argument("--model-variant", choices=("fl2av", "ref2av"))
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--config_json", required=True)
    args = parser.parse_args()
    if args.model_cls == "minimax_h3":
        # The H3 metadata skeleton imports inference operators. They need no
        # accelerator in the dedicated process that populates host storage.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["SKIP_PLATFORM_CHECK"] = "1"
    try:
        config = build_startup_config(vars(args), configure_runtime=False)
        name = config.get("cpu_weight_store")
        if not name:
            parser.error(f"Set cpu_weight_store in {args.config_json} and use the same config for inference")
        files, dtype, layouts = preload_files(config)
        for path in files:
            if not path.exists():
                raise FileNotFoundError(f"Missing weight file: {path}")
        logger.info("Preloading {} checkpoint entries into '{}' from {}", len(files), name, args.config_json)
        serve(name, files, dtype, layouts=layouts)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
