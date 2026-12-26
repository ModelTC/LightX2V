"""Recipe validation and policy samplers for the standalone SDXL trainer."""

import math

from omegaconf import OmegaConf

from lightx2v_rl.algorithms.multistep import POLICY_SAMPLERS
from lightx2v_rl.training.reward_placement import validate_standalone_placement

LONGCAT_SAMPLERS = ("longcat", "longcat_geo")
SDXL_POLICY_SAMPLERS = POLICY_SAMPLERS | {name: name for name in LONGCAT_SAMPLERS}


def validate_sdxl(config, world_size=None):
    def integer(path, minimum=1):
        value = OmegaConf.select(config, path)
        if type(value) is not int or value < minimum:
            raise ValueError(f"{path} must be an integer >= {minimum}.")
        return value

    def number(path, minimum=0, inclusive=False):
        value = OmegaConf.select(config, path)
        if type(value) not in (int, float) or not math.isfinite(value) or value < minimum or (not inclusive and value == minimum):
            raise ValueError(f"Invalid positive number for {path}.")

    if config.algorithm != "diffusionart" and config.algorithm not in SDXL_POLICY_SAMPLERS:
        raise ValueError(f"Unsupported SDXL algorithm: {config.algorithm}.")
    prompts = integer("sampling.prompts_per_rollout")
    if world_size is not None and prompts % world_size:
        raise ValueError("sampling.prompts_per_rollout must divide evenly across the training ranks.")
    if integer("sampling.samples_per_prompt", 2) % 2:
        raise ValueError("SDXL needs an even number of samples per prompt for two update windows.")
    for name in ("height", "width"):
        if integer(f"sampling.{name}", 64) % 8:
            raise ValueError("SDXL image dimensions must be multiples of 8.")
    for key in (
        "sampling.steps",
        "sampling.microbatch",
        "training.microbatch",
        "training.max_updates",
        "training.rollouts",
        "training.lora_rank",
        "training.lora_alpha",
        "training.checkpoint_every",
        "evaluation.sampling_steps",
        "evaluation.batch_size",
    ):
        integer(key)
    for key in ("training.seed", "evaluation.seed", "evaluation.every_updates", "evaluation.num_visualizations"):
        integer(key, 0)
    selection = config.training.get("timestep_selection", "configured")
    if selection not in ("configured", "high_noise"):
        raise ValueError("training.timestep_selection must be configured or high_noise.")
    if selection == "high_noise" and config.sampling.steps < 4:
        raise ValueError("DiffusionART-Flash requires at least four rollout steps.")
    if config.algorithm in SDXL_POLICY_SAMPLERS:
        steps = integer("sampling.steps", 2)
        if selection != "configured":
            raise ValueError("Flash timestep selection is only available for DiffusionART.")
        if config.algorithm == "flow_grpo_fast" and integer("sampling.cps_window") >= steps:
            raise ValueError("sampling.cps_window must be smaller than sampling.steps.")
        number("training.ratio_clip")
        number("training.adv_clip")
        if config.training.ratio_clip >= 1:
            raise ValueError("Expected training.ratio_clip < 1.")
        if config.algorithm == "longcat_geo":
            number("training.geo_reweight_multiplier")
            if any(config.sampling.get(key) is not None for key in ("noise_level", "noise_cap")):
                raise ValueError("LongCat-Geo computes its noise scale from the schedule. Set sampling.noise_level and sampling.noise_cap to null.")
        else:
            number("sampling.noise_level")
            if config.sampling.noise_level > 1:
                raise ValueError("Expected sampling.noise_level <= 1.")
        if config.algorithm in LONGCAT_SAMPLERS:
            limits = config.sampling.get("sde_steps_range")
            if not OmegaConf.is_list(limits) or len(limits) != 2 or any(type(i) is not int for i in limits) or not 0 <= limits[0] <= limits[1] < steps - 1:
                raise ValueError("sampling.sde_steps_range must be an inclusive range of nonterminal positions.")
            if config.algorithm == "longcat":
                number("sampling.noise_cap")
            number("training.reference_kl_beta", inclusive=True)
    for key in (
        "training.learning_rate",
        "training.epsilon",
        "training.grad_clip",
        "training.reference_noise",
        "training.kl_threshold",
        "training.guidance_gain",
        "reward.pickscore_scale",
    ):
        number(key)
    number("training.weight_decay", inclusive=True)
    number("sampling.guidance_scale", minimum=1, inclusive=True)
    number("evaluation.guidance_scale", minimum=1, inclusive=True)
    if type(config.training.get("detach_uncond", False)) is not bool:
        raise ValueError("training.detach_uncond must be boolean.")
    if len(config.training.betas) != 2 or any(type(b) not in (int, float) or not 0 <= b < 1 for b in config.training.betas):
        raise ValueError("training.betas must contain two numbers in [0, 1).")
    if config.training.precision not in {"fp16", "bf16"}:
        raise ValueError("training.precision must be fp16 or bf16.")
    if type(config.reward.get("multireward", False)) is not bool:
        raise ValueError("reward.multireward must be boolean.")
    normalization = config.reward.get("multireward_normalization", "group")
    if normalization not in ("group", "max_group_std"):
        raise ValueError("reward.multireward_normalization must be group or max_group_std.")
    if "multireward_normalization" in config.reward and not config.reward.get("multireward", False):
        raise ValueError("reward.multireward_normalization requires the DiffusionART multi-reward recipe.")
    if config.reward.get("multireward", False):
        from lightx2v_rl.rewards.endpoint_pool import normalize_endpoints

        integer("reward.max_concurrent_samples")
        number("reward.timeout_seconds")
        normalize_endpoints(config.reward.multireward_endpoint, name="multireward_endpoint")
    for key in ("pickscore_weight", "hps_weight", "unifiedreward_weight"):
        number(f"reward.{key}", inclusive=True)
    if not any(config.reward[key] for key in ("pickscore_weight", "hps_weight", "unifiedreward_weight")):
        raise ValueError("SDXL requires at least one active image reward.")
    validate_standalone_placement(config.reward)
