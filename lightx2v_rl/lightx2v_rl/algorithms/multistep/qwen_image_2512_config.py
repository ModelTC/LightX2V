"""Configuration for Qwen-Image-2512's multi-step T2I recipes."""

import math

from omegaconf import OmegaConf

from lightx2v_rl.algorithms.multistep import POLICY_SAMPLERS
from lightx2v_rl.rewards import responses_api

SAMPLERS = {
    **POLICY_SAMPLERS,
    "diffusionnft_on_policy": "dpmpp",
    "diffusionnft_ema": "dpmpp",
    "diffusionart": "ode",
    "longcat_geo": "geo",
}


def validate_qwen_image_2512(config):
    method = config.get("algorithm")
    if method not in SAMPLERS:
        raise ValueError(f"Qwen-Image-2512 algorithm must be one of {', '.join(SAMPLERS)}.")

    def integer(path, minimum):
        value = OmegaConf.select(config, path)
        if type(value) is not int or value < minimum:
            raise ValueError(f"{path} must be an integer of at least {minimum}.")
        return value

    def number(path, minimum, maximum=math.inf, *, inclusive=False, default=None):
        value = OmegaConf.select(config, path, default=default)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{path} must be a finite number.")
        if value < minimum or (not inclusive and value == minimum) or value > maximum:
            raise ValueError(f"{path} is outside the supported range.")

    steps = integer("sampling.steps", 2)
    if any(integer(f"sampling.{axis}", 16) % 16 for axis in ("height", "width")):
        raise ValueError("sampling.height and sampling.width must be multiples of 16.")
    integer("sampling.max_sequence_length", 1)
    group_size = integer("sampling.group_size", 2)
    if method != "diffusionnft_on_policy" and group_size % 2:
        raise ValueError("sampling.group_size must be even for two disjoint updates.")
    if method == "flow_grpo_fast" and integer("sampling.cps_window", 1) >= steps:
        raise ValueError("sampling.cps_window must be smaller than sampling.steps.")
    number("sampling.noise_level", 0, 1)
    for field in ("rollouts", "lora_rank", "lora_alpha", "checkpoint_every", "gpus_per_replica"):
        integer(f"training.{field}", 1)
    for field in ("seed", "ema_delay"):
        integer(f"training.{field}", 0)
    for field in ("learning_rate", "grad_clip", "kl_threshold", "adv_clip", "nft_beta"):
        number(f"training.{field}", 0)
    number("training.ratio_clip", 0, math.nextafter(1.0, 0.0))
    number("training.ema_max", 0, math.nextafter(1.0, 0.0), inclusive=True)
    for field in ("ema_rate", "weight_decay", "gpu_headroom_gib"):
        number(f"training.{field}", 0, inclusive=True)
    if method == "longcat_geo":
        from lightx2v_rl.algorithms.fewstep.image_config import validate_image_fewstep

        if not config.reward.get("pickscore_only") or not config.reward.get("multireward"):
            raise ValueError("Qwen-Image-2512 LongCat-Geo requires the GenEval-data PickScore scoring recipe.")
        return validate_image_fewstep(config, model_name="Qwen-Image-2512")
    for field in ("unifiedreward_weight", "hps_weight"):
        number(f"reward.{field}", 0, inclusive=True)
    number("reward.pickscore_weight", 0, inclusive=True, default=0)
    if not any(config.reward.get(field, 0) for field in ("unifiedreward_weight", "hps_weight", "pickscore_weight")):
        raise ValueError("At least one image reward weight must be positive.")
    if "multireward_normalization" in config.reward:
        if method != "dancegrpo":
            raise ValueError("reward.multireward_normalization requires DanceGRPO in the Qwen-Image-2512 backend.")
        if config.reward.multireward_normalization not in ("group", "max_group_std"):
            raise ValueError("reward.multireward_normalization must be group or max_group_std.")
    backend = config.reward.get("unifiedreward_backend", "local")
    if backend not in {"local", "responses"}:
        raise ValueError("reward.unifiedreward_backend must be local or responses.")
    if backend == "responses" and config.reward.unifiedreward_weight:
        responses_api.validate_options(
            config.reward.get("unifiedreward_api_base_url"),
            config.reward.get("unifiedreward_api_model"),
            config.reward.get("unifiedreward_api_max_retries", 2),
        )
    for path in ("model_path", "training.output_dir"):
        value = OmegaConf.select(config, path)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{path} must be a nonempty path.")
    files = config.data.train_files
    if isinstance(files, str):
        files = [files]
    if not files or not all(isinstance(path, str) and path.strip() for path in files):
        raise ValueError("data.train_files must point to one or more OpenGPT4o JSONL files.")
