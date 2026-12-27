"""Translate LightX2V's existing reward recipes into verl-omni native deployments."""

import os

from omegaconf import OmegaConf

from lightx2v_rl.paths import repository_path
from lightx2v_rl.rewards.native import local_models


def placement(reward):
    value = reward.get("placement", "http")
    if value not in ("http", "colocate"):
        raise ValueError("reward.placement must be http or colocate.")
    return value


def validate_standalone_placement(reward):
    if placement(reward) == "colocate":
        if reward.get("pickscore_placement") == "rank":
            raise ValueError("The shared reward pool requires HTTP endpoints, not PickScore rank placement.")
        models, judge = local_models("image", reward)
        if not models and not judge:
            raise ValueError("Colocated placement requires an active local reward. Responses API uses HTTP.")


def configure_verl_reward(config):
    """Keep the existing scoring rules and let verl-omni own placement and dispatch."""
    reward = config.reward
    if placement(reward) == "http":
        return
    if reward.get("models") or reward.get("reward_functions") or reward.reward_model.get("enable", False):
        raise ValueError("reward.placement=colocate expects a bundled LightX2V visual reward recipe.")
    if reward.reward_model.get("enable_resource_pool", False):
        raise ValueError("Colocated rewards use the ActorRollout resource pool.")
    if config.trainer.v1.trainer_mode != "sync":
        raise ValueError("reward.placement=colocate requires the synchronous trainer.")
    custom = reward.custom_reward_function
    task = {
        "pkg://lightx2v_rl.rewards.image_client": "image",
        "pkg://lightx2v_rl.rewards.client": "video",
    }.get(custom.path)
    if task is None:
        raise ValueError("Select an image or video reward recipe before enabling colocated rewards.")
    settings = OmegaConf.to_container(custom.reward_kwargs, resolve=True)
    models, judge = local_models(task, settings)
    if not models and not judge:
        raise ValueError("Colocated placement requires an active local reward. Responses API uses HTTP.")
    world_size = int(config.trainer.get("nnodes", 1)) * int(config.trainer.n_gpus_per_node)
    devices = reward.get("colocate_devices", list(range(world_size)))
    if OmegaConf.is_list(devices):
        devices = list(devices)
    if not isinstance(devices, list) or not devices or any(type(x) is not int or not 0 <= x < world_size for x in devices):
        raise ValueError("reward.colocate_devices must contain ActorRollout GPU bundle indices.")
    if len(devices) != len(set(devices)):
        raise ValueError("reward.colocate_devices must contain unique indices.")
    batch_size = reward.get("colocate_dispatch_batch_size", 1)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("reward.colocate_dispatch_batch_size must be a positive integer.")
    executor = {"task": task, "settings": settings}
    for key, env in (
        ("assets_root", "LIGHTX2V_RL_REWARD_ASSETS"),
        ("reward_python", "LIGHTX2V_REWARD_PYTHON"),
        ("hpsv3_plus_plus_python", "LIGHTX2V_HPSV3_PLUS_PLUS_PYTHON"),
        ("unifiedreward_python", "LIGHTX2V_UNIFIEDREWARD_PYTHON"),
        ("unifiedreward_model", "LIGHTX2V_UNIFIEDREWARD_MODEL"),
    ):
        value = reward.get(key) or os.environ.get(env)
        if value:
            executor[key] = repository_path(value)

    # Existing advantage weights interpolate the custom scorer settings. Resolve
    # them before switching to a named reward function.
    config.algorithm.reward_advantage.weights = OmegaConf.to_container(config.algorithm.reward_advantage.weights, resolve=True)
    custom.path = None
    reward.reward_manager = {
        "_target_": "verl.workers.config.reward_model.RewardManagerConfig",
        "source": "importlib",
        "name": "LightX2VVisualRewardManager",
        "module": {
            "_target_": "verl.trainer.config.config.ModuleConfig",
            "path": "pkg://lightx2v_rl.backends.verl_omni.reward_manager",
        },
    }
    reward.models = {
        "visual": {
            "backend": "native",
            "offload": True,
            "placement": {"devices": devices},
            "dispatch_batch_size": batch_size,
            "executor": {"model": "lightx2v_rl.rewards.native:NativeVisualReward", "kwargs": executor},
        }
    }
    reward.reward_functions = {
        "visual": {
            "path": "pkg://lightx2v_rl.rewards.native",
            "name": "compute_score",
            "required": True,
            "weight": 1.0,
        }
    }
