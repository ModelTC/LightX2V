from lightx2v.models.runners.config import load_checkpoint_config, merge_config, normalize_num_frames


def load_config(deployment_config):
    config = merge_config({"vae_stride": (4, 8, 8), "patch_size": (1, 2, 2)} | load_checkpoint_config(deployment_config), deployment_config)
    normalize_num_frames(config)
    return config
