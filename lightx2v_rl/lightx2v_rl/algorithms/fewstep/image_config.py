"""Recipe validation for standalone few-step image training."""

import math

from omegaconf import OmegaConf

from lightx2v_rl.algorithms.fewstep.config import FewStepConfig
from lightx2v_rl.rewards import responses_api
from lightx2v_rl.rewards.endpoint_pool import normalize_endpoints


def pickscore_placement(reward):
    return reward.get("pickscore_placement", "http")


def validate_image_fewstep(config, *, model_name):
    def integer(path, minimum):
        value = OmegaConf.select(config, path)
        if type(value) is not int or value < minimum:
            raise ValueError(f"{path} must be an integer of at least {minimum}.")
        return value

    def number(path, *, positive=False, default=None):
        value = OmegaConf.select(config, path, default=default)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and value == 0):
            raise ValueError(f"{path} must be a finite {'positive' if positive else 'nonnegative'} number.")

    steps = integer("sampling.steps", 2)
    for axis in ("height", "width"):
        if integer(f"sampling.{axis}", 16) % 16:
            raise ValueError(f"sampling.{axis} must be a multiple of 16.")
    group_size = integer("sampling.group_size", 2)
    integer("sampling.max_sequence_length", 1)
    for field in ("rollouts", "lora_rank", "lora_alpha", "checkpoint_every"):
        integer(f"training.{field}", 1)
    integer("training.seed", 0)
    for field in ("learning_rate", "grad_clip"):
        number(f"training.{field}", positive=True)
    number("training.weight_decay")
    for field in ("unifiedreward_weight", "hps_weight"):
        number(f"reward.{field}")
    number("reward.pickscore_weight", default=0)
    placement = pickscore_placement(config.reward)
    if placement not in ("rank", "http"):
        raise ValueError("reward.pickscore_placement must be rank or http.")
    if placement == "rank" and "pickscore_endpoint" in config.reward:
        raise ValueError("reward.pickscore_endpoint requires reward.pickscore_placement=http.")
    if not any(config.reward.get(field, 0) for field in ("unifiedreward_weight", "hps_weight", "pickscore_weight")):
        raise ValueError("At least one image reward weight must be positive.")
    backend = config.reward.get("unifiedreward_backend", "local")
    if backend not in {"local", "responses"}:
        raise ValueError("reward.unifiedreward_backend must be local or responses.")
    if backend == "responses" and config.reward.unifiedreward_weight:
        responses_api.validate_options(
            config.reward.get("unifiedreward_api_base_url"),
            config.reward.get("unifiedreward_api_model"),
            config.reward.get("unifiedreward_api_max_retries", 2),
        )
    algorithm = config.get("algorithm", "fewstep")
    pickscore_only = config.reward.get("pickscore_only", False)
    if type(pickscore_only) is not bool:
        raise ValueError("reward.pickscore_only must be boolean.")
    train_geneval_only = config.reward.get("train_geneval_only", False)
    if type(train_geneval_only) is not bool:
        raise ValueError("reward.train_geneval_only must be boolean.")
    if train_geneval_only and (algorithm != "longcat_geo" or not config.reward.get("multireward", False)):
        raise ValueError(f"reward.train_geneval_only requires {model_name} LongCat-Geo with GenEval scoring configured.")
    if pickscore_only and (not config.reward.get("multireward", False) or train_geneval_only or OmegaConf.select(config, "evaluation.geneval_only", default=False)):
        raise ValueError("reward.pickscore_only requires the shared scoring recipe with GenEval-only scoring disabled.")
    if "evaluation" in config:
        if type(config.evaluation.get("geneval_only", False)) is not bool:
            raise ValueError("evaluation.geneval_only must be boolean.")
        if integer("evaluation.every_updates", 0):
            if not config.reward.get("multireward", False) or not config.data.get("val_files"):
                raise ValueError(f"{model_name} evaluation requires the GenEval validation manifest.")
            integer("evaluation.sampling_steps", 2)
            integer("evaluation.seed", 0)
            if "num_visualizations" in config.evaluation:
                integer("evaluation.num_visualizations", 0)
            if config.evaluation.guidance_scale != 1.0:
                raise ValueError(f"{model_name} evaluation uses CFG 1 in this recipe.")
    if config.reward.get("multireward", False):
        if algorithm not in ("diffusionart", "longcat_geo"):
            raise ValueError(f"{model_name} multi-reward scoring requires DiffusionART-Flash or LongCat-Geo.")
        if config.reward.get("multireward_normalization", "group") not in ("group", "max_group_std"):
            raise ValueError("reward.multireward_normalization must be group or max_group_std.")
        normalize_endpoints(config.reward.multireward_endpoint, name="multireward_endpoint")
        integer("reward.max_concurrent_samples", 1)
        number("reward.timeout_seconds", positive=True)
    if algorithm == "diffusionart":
        pool_size = config.training.get("high_noise_pool_size", 4)
        if type(pool_size) is not int or not 2 <= pool_size <= steps:
            raise ValueError("training.high_noise_pool_size must be an integer between 2 and sampling.steps.")
        if group_size % 2:
            raise ValueError(f"{model_name} DiffusionART-Flash requires an even group size.")
        if config.training.timestep_selection != "high_noise":
            raise ValueError(f"{model_name} DiffusionART-Flash requires training.timestep_selection=high_noise.")
        for field in ("guidance_gain", "reference_noise", "kl_threshold"):
            number(f"training.{field}", positive=True)
        return None
    if algorithm == "longcat_geo":
        limits = config.sampling.get("sde_steps_range")
        if not OmegaConf.is_list(limits) or len(limits) != 2 or any(type(i) is not int for i in limits) or not 0 <= limits[0] <= limits[1] < steps - 1:
            raise ValueError(f"{model_name} LongCat-Geo requires branch indices between 0 and sampling.steps - 2.")
        number("training.reference_kl_beta")
        number("training.adv_clip", positive=True)
        number("training.ratio_clip", positive=True)
        if config.training.ratio_clip >= 1 or config.fewstep.bridge != "geo":
            raise ValueError(f"{model_name} LongCat-Geo requires ratio_clip < 1 and the Geo bridge.")
    elif algorithm != "fewstep":
        raise ValueError(f"Unsupported {model_name} training algorithm: {algorithm}.")
    options = OmegaConf.to_container(config.fewstep, resolve=True)
    if algorithm == "longcat_geo":
        options.update(
            clip_range=config.training.ratio_clip,
            adv_clip_max=config.training.adv_clip,
            kl_beta=config.training.reference_kl_beta,
        )
    if options.keys() & {"min_steps", "max_steps", "timestep_shift", "timestep_sampling_mode"}:
        raise ValueError(f"{model_name} uses sampling.steps and the checkpoint's fixed sigma schedule.")
    return FewStepConfig(**options, min_steps=steps, max_steps=steps)
