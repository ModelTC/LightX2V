"""Start the existing CPU weight store using the worker's deployment config."""

import argparse
import json
import os
from pathlib import Path

import torch
from loguru import logger

from lightx2v.common.offload.cpu_weight_store import query_store_status, serve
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

        dit_quantized = bool(config.get("dit_quantized", False))
        dit = Path(config["dit_quantized_ckpt"]) if dit_quantized and config.get("dit_quantized_ckpt") else Path(config["dit_original_ckpt"])
        fused = bool(config.get("use_fused_qkv", dit_quantized))
        contiguous = bool(config.get("cpu_offload_block_contiguous", False))
        files = [dit] if (fused or contiguous) else checkpoint_files(dit)
        quant_scheme = config.get("dit_quant_scheme", "Default") if dit_quantized else "Default"
        layouts.update(dict.fromkeys(files, dit_store_layout(fused, contiguous=contiguous, quant_scheme=quant_scheme)))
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

    from lightx2v.models.networks.wan.shared_block_weights import wan_dit_store_layout
    from lightx2v.models.video_encoders.hf.wan.checkpoint import wan_vae_store_layout

    dit_layout, dit_dtype = wan_dit_store_layout(config)
    contiguous = bool(config.get("cpu_offload_block_contiguous", False))
    dit_quantized = bool(config.get("dit_quantized", False))

    def dit_entries(target):
        path = Path(target)
        # Publish an NVFP4 shard set and its optional calibration as one snapshot.
        if contiguous or (dit_layout and dit_layout.sidecar):
            return [path]
        return checkpoint_files(path)

    if config["model_cls"] == "wan2.2_moe":
        dit_files = []
        if dit_quantized:
            for noise in ("high_noise", "low_noise"):
                dit_files.extend(dit_entries(config.get(f"{noise}_quantized_ckpt") or root / f"{noise}_model"))
        elif dit := config.get("dit_original_ckpt") or config.get("transformer_model_path"):
            dit_files.extend(dit_entries(dit))
        else:
            for noise in ("high_noise", "low_noise"):
                dit_files.extend(dit_entries(config.get(f"{noise}_original_ckpt") or root / f"{noise}_model"))
    elif dit_quantized:
        dit_files = dit_entries(config.get("dit_quantized_ckpt") or root)
    else:
        dit = config.get("dit_original_ckpt") or config.get("transformer_model_path")
        legacy_distill = root / "distill_model.pt"
        if not dit and config.get("distill_method") and legacy_distill.is_file():
            dit_files = [legacy_distill]
        else:
            dit_files = dit_entries(dit or root)

    files = list(dit_files)
    dtypes = dict.fromkeys(dit_files, dit_dtype)
    if dit_layout is not None:
        layouts.update(dict.fromkeys(dit_files, dit_layout))

    if config.get("t5_quantized", False):
        t5_quant_scheme = config.get("t5_quant_scheme")
        if not t5_quant_scheme:
            raise ValueError("t5_quantized=true requires t5_quant_scheme")
        t5_name = f"models_t5_umt5-xxl-enc-{t5_quant_scheme.split('-')[0]}.pth"
        t5_path = Path(find_torch_model_path(config, "t5_quantized_ckpt", t5_name))
        dtypes[t5_path] = None
    else:
        t5_path = Path(find_torch_model_path(config, "t5_original_ckpt", "models_t5_umt5-xxl-enc-bf16.pth"))
        dtypes[t5_path] = torch.bfloat16
    files.append(t5_path)

    vae_dtype_cfg = config.get("vae_weight_dtype") or config.get("vae_dtype")
    vae_dtype = DTYPE_MAP[vae_dtype_cfg] if isinstance(vae_dtype_cfg, str) else (vae_dtype_cfg or GET_DTYPE())
    vae_path = Path(find_torch_model_path(config, "vae_path", config.get("vae_name", "Wan2.1_VAE.pth")))
    files.append(vae_path)
    dtypes[vae_path] = vae_dtype
    if (vae_layout := wan_vae_store_layout()) is not None:
        layouts[vae_path] = vae_layout
    return files, dtypes, layouts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_cls", required=True, choices=("wan2.1", "wan2.2_moe", "minimax_h3"))
    parser.add_argument("--task", choices=("t2v", "i2v"))
    parser.add_argument("--model-variant", choices=("fl2av", "ref2av"))
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--config_json", required=True)
    parser.add_argument("--status", action="store_true", help="Query store status and exit (0=ready, 2=loading, 1=not_running/failed)")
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
        if args.status:
            status = query_store_status(name)
            print(json.dumps(status))
            raise SystemExit(0 if status["status"] == "ready" else 2 if status["status"] == "loading" else 1)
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
