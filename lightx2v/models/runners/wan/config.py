import os

from lightx2v.models.runners.config import check_path_exists, load_checkpoint_config, normalize_num_frames
from lightx2v.utils.set_config import merge_config

WAN_DEFAULTS = {
    "vae_stride": (4, 8, 8),
    "patch_size": (1, 2, 2),
    "use_image_encoder": True,
}


def find_torch_model_path(config, ckpt_config_key, filename):
    """Prefer an explicit Wan checkpoint, then search variants before the model root."""
    if path := config.get(ckpt_config_key):
        return path

    for directory in ("distill_int8", "distill_fp8", "distill_models", "int8", "fp8", "original", ""):
        path = os.path.join(config["model_path"], directory, filename)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"PyTorch model file '{filename}' not found.\nPlease download the model from https://huggingface.co/lightx2v/ or specify the model path in the configuration file.")


def resolve_moe_paths(config):
    def resolve(path, subfolder):
        if path:
            check_path_exists(path)
            return path
        path = os.path.join(config["model_path"], subfolder)
        if not os.path.isdir(path):
            raise FileNotFoundError(f"Model directory not found: {path}")
        return path

    quantized = config.get("dit_quantized", False)
    # Only the high-noise expert falls back to its original checkpoint in quantized mode.
    high = config.get("high_noise_quantized_ckpt") if quantized else None
    high = high or config.get("high_noise_original_ckpt")
    low = config.get("low_noise_quantized_ckpt" if quantized else "low_noise_original_ckpt")
    return resolve(high, "high_noise_model"), resolve(low, "low_noise_model")


def load_config(deployment_config):
    config = merge_config(WAN_DEFAULTS | load_checkpoint_config(deployment_config), deployment_config)
    normalize_num_frames(config)
    return config


def load_animate2_config(deployment_config):
    config = load_config(deployment_config)
    if config.get("lora_configs") and config.get("lora_mode", "merge") == "merge" and int((config.get("parallel") or {}).get("tensor_p_size", 1)) > 1:
        raise ValueError(
            "Wan-Animate-2 cannot merge LoRA into tensor-parallel weights. "
            "Keep the parallel layout and load a checkpoint with the LoRA merged offline "
            "(dit_original_ckpt for the eight-GPU BF16 preset). Remove lora_configs from the preset."
        )
    return config
