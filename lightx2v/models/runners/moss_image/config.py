import os

from lightx2v.models.runners.config import read_checkpoint_config, read_config
from lightx2v.utils.set_config import merge_config


def load_config(deployment_config):
    model_path = deployment_config["model_path"]
    config = read_checkpoint_config(model_path, ("transformer",))
    scheduler = read_config(os.path.join(model_path, "scheduler", "scheduler_config.json"))
    config.update(
        num_train_timesteps=scheduler["num_train_timesteps"],
        sample_shift=scheduler["shift"],
        training_shift=scheduler["training_shift"],
        offload_granularity="model",
        use_compile=True,
        warmup=True,
        size=[1024, 1024],
        save_result_path="save_results/moss_image.png",
        infer_steps=50,
        sample_guide_scale=3.0,
        uncond_skip_layers=[22],
    )
    config = merge_config(config, deployment_config)
    config["enable_cfg"] = config["sample_guide_scale"] != 1.0
    if any(not 0 <= index < config["num_layers"] for index in config["uncond_skip_layers"]):
        raise ValueError("uncond_skip_layers must contain zero-based DiT block indices")
    return config
