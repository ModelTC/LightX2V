import os

from lightx2v.models.runners.config import CHECKPOINT_SUBFOLDERS, check_path_exists, load_quantized_config, load_vae_config, normalize_num_frames, read_config
from lightx2v.utils.set_config import merge_config


def _load_ltx25_config(model_config, deployment_config):
    model_path = deployment_config["model_path"]
    model_config.setdefault("dit_original_ckpt", os.path.join(model_path, "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors"))
    transformer_path = deployment_config.get("dit_original_ckpt", model_config["dit_original_ckpt"])
    if not transformer_path:
        raise ValueError("LTX-2.5 requires dit_original_ckpt in the config")

    # The release has no config.json. Use the transformer metadata as the base
    # architecture, keeping checkpoint and deployment overrides.
    if os.path.isfile(transformer_path):
        from safetensors import SafetensorError

        from lightx2v.models.networks.ltx2.checkpoint import read_ltx2_config

        try:
            checkpoint_config = read_ltx2_config(transformer_path)
            if not isinstance(checkpoint_config, dict):
                raise ValueError("Expected a JSON object in safetensors metadata 'config'")
            transformer_config = dict(checkpoint_config.get("transformer", {}))
        except (OSError, SafetensorError, ValueError, TypeError) as exc:
            raise ValueError(f"Failed to read LTX-2.5 transformer metadata from {transformer_path}: {exc}") from exc
        transformer_config.pop("rope_type", None)
        model_config = transformer_config | model_config
    else:
        check_path_exists(transformer_path)

    config = merge_config(model_config, deployment_config)
    files = {
        "text_encoder_original_ckpt": "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
        "video_vae_original_ckpt": "vae/ltx-2.5-video-vae-bf16.safetensors",
        "audio_vae_original_ckpt": "vae/ltx-2.5-audio-vae-bf16.safetensors",
    }
    if config.get("use_upsampler", False):
        files["upsampler_original_ckpt"] = "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
    for key, filename in files.items():
        path = config.setdefault(key, os.path.join(model_path, filename))
        if not path:
            raise ValueError(f"LTX-2.5 requires {key} in the config")
        check_path_exists(path)

    # Requests with an explicit frame count do not need the duration predictor.
    if config.get("auto_duration", True):
        if config.get("duration_head_original_ckpt") is None:
            path = os.path.join(model_path, "model_patches/ltx-2.5-duration-head-bf16.safetensors")
            if os.path.isfile(path):
                config["duration_head_original_ckpt"] = path
        else:
            check_path_exists(config["duration_head_original_ckpt"])
    return config


def load_config(deployment_config):
    model_path = deployment_config["model_path"]
    model_config = {}
    for subfolder in CHECKPOINT_SUBFOLDERS:
        path = os.path.join(model_path, subfolder, "config.json")
        if os.path.exists(path):
            model_config = read_config(path)
            if subfolder in ("", "transformer"):
                # Checkpoint rope_type describes its layout, not the runtime RoPE implementation.
                model_config.pop("rope_type", None)
            break
    model_config.update(load_quantized_config(deployment_config))
    model_config.update(load_vae_config(deployment_config))
    if deployment_config["model_cls"] == "ltx2_5":
        config = _load_ltx25_config(model_config, deployment_config)
    else:
        config = merge_config(model_config, deployment_config)
    config["vae_stride"] = config["vae_scale_factors"]
    normalize_num_frames(config)
    return config
