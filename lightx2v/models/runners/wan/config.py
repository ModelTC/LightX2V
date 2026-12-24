from lightx2v.models.runners.config import load_checkpoint_config, normalize_num_frames
from lightx2v.utils.model_paths import check_path_exists
from lightx2v.utils.set_config import merge_config

WAN_DEFAULTS = {
    "vae_stride": (4, 8, 8),
    "patch_size": (1, 2, 2),
    "use_image_encoder": True,
}


def validate_wan_paths(config):
    if config["model_cls"] == "infinitetalk":
        if not config.get("adapter_model_path"):
            raise ValueError("InfiniteTalk requires adapter_model_path in config.")
        check_path_exists(config["adapter_model_path"])
        return
    for key in ("high_noise_original_ckpt", "high_noise_quantized_ckpt", "low_noise_original_ckpt", "low_noise_quantized_ckpt"):
        check_path_exists(config.get(key))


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
