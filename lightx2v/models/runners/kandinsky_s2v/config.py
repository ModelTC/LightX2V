import math
from os.path import abspath
from pathlib import Path

from lightx2v.common.request import get_input_value
from lightx2v.models.runners.config import read_config
from lightx2v.utils.set_config import merge_config

# (height, width) buckets the checkpoints were trained on.
RESOLUTIONS = ((512, 512), (768, 512), (512, 768))


def load_config(deployment_config):
    """Read a Kandinsky S2V 1.0 checkpoint in the Diffusers layout."""
    root = Path(abspath(deployment_config["model_path"]))
    model_config = read_config(root / "transformer" / "config.json")
    if model_config.get("_class_name") != "KandinskyS2VTransformer3DModel":
        raise ValueError(f"Expected a Kandinsky S2V 1.0 transformer at {root / 'transformer'}")
    scheduler_config = read_config(root / "scheduler" / "scheduler_config.json")
    scheduler = scheduler_config.get("_class_name")
    if scheduler == "PiflowScheduler":
        model_config.update(
            n_grid=scheduler_config["n_grid"],
            piflow_eps=scheduler_config["eps"],
            final_step_size_scale=scheduler_config["final_step_size_scale"],
            num_policy_substeps=scheduler_config["num_policy_substeps"],
        )
    elif scheduler != "FlowMatchEulerDiscreteScheduler":
        raise ValueError(f"Unknown Kandinsky S2V scheduler: {scheduler}")
    distilled = scheduler == "PiflowScheduler"
    if model_config["out_visual_dim"] != model_config["in_visual_dim"] * model_config.get("n_grid", 1):
        raise ValueError("Kandinsky S2V transformer output width does not match the scheduler")

    model_config.update(
        dit_original_ckpt=str(root / "transformer"),
        num_heads=model_config["model_dim"] // sum(model_config["axes_dims"]),
        sample_shift=scheduler_config["shift"],
        guidance_scale=1.0 if distilled else 3.0,
        num_train_timesteps=scheduler_config["num_train_timesteps"],
        infer_steps=16 if distilled else 49,
        fps=25,
        num_latent_frames=32,
        attn_type="torch_sdpa",
    )
    config = merge_config(model_config, deployment_config)
    config["distilled"] = distilled
    scale = config["guidance_scale"]
    if type(scale) not in (int, float) or not math.isfinite(scale) or scale < 0:
        raise ValueError("guidance_scale must be a finite nonnegative number")
    if distilled and scale != 1.0:
        raise ValueError("Kandinsky S2V distilled checkpoints run without guidance")
    if config.get("use_compile") and config.get("compile_backend", "default") == "default":
        # Keep the BF16 rounding between RMSNorm and FP32 RoPE. FramePack carries errors into later chunks.
        config["compile_options"] = {"emulate_precision_casts": True, **config.get("compile_options", {})}
    _validate_config(config)
    return config


def _validate_config(config):
    if type(config["infer_steps"]) is not int or config["infer_steps"] < 1:
        raise ValueError("infer_steps must be a positive integer")
    if any(type(config[key]) is not int or config[key] != value for key, value in (("fps", 25), ("num_latent_frames", 32))):
        raise ValueError("Kandinsky S2V generates 32 latent frames per chunk at 25 fps")
    for key in ("enable_cfg", "lazy_load", "unload_modules", "dit_quantized", "t5_quantized", "lora_configs", "lora_path", "model_variant", "cpu_offload_block_contiguous"):
        if config.get(key):
            raise ValueError(f"Kandinsky S2V does not support {key}")
    resolution = get_input_value(config, "size", None)
    if resolution and tuple(resolution) not in RESOLUTIONS:
        raise ValueError(f"size must be one of {[list(size) for size in RESOLUTIONS]} as [height, width], or empty")
    if config.get("feature_caching", "NoCaching") != "NoCaching":
        raise ValueError("Kandinsky S2V requires feature_caching=NoCaching")
    if type(config.get("dit_offload_during_decode", False)) is not bool:
        raise ValueError("dit_offload_during_decode must be a boolean")
    if config.get("cpu_offload") and config.get("offload_granularity", "block") != "block":
        raise ValueError("Kandinsky S2V CPU offload requires offload_granularity=block")
    if config["attn_type"] != "torch_sdpa":
        raise ValueError("Kandinsky S2V requires attn_type=torch_sdpa")
    parallel = config.get("parallel") or {}
    if any(parallel.get(key, 1) != 1 for key in ("cfg_p_size", "tensor_p_size", "pp_size")):
        raise ValueError("Kandinsky S2V supports sequence parallelism only")
    size = parallel.get("seq_p_size", 1)
    if type(size) is not int or size < 1 or config["num_heads"] % size:
        raise ValueError(f"parallel.seq_p_size must be a positive divisor of the {config['num_heads']} attention heads")
    if size > 1 and parallel.get("seq_p_attn_type", "ulysses") != "ulysses":
        raise ValueError("Kandinsky S2V sequence parallelism requires parallel.seq_p_attn_type=ulysses")
    defaults = {"seq_p_head_parallel": False, "seq_p_tensor_fusion": False, "seq_p_a2a_backend": "torch", "seq_p_prepost_backend": "torch", "seq_p_quant_scheme": None}
    for key, default in defaults.items():
        if parallel.get(key, default) != default:
            raise ValueError(f"Kandinsky S2V does not support parallel.{key}")
