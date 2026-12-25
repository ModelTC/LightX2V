from os.path import abspath
from pathlib import Path

from lightx2v.models.runners.config import read_config
from lightx2v.utils.set_config import merge_config


def load_config(deployment_config):
    root = Path(abspath(deployment_config["model_path"]))
    shared = root.parent / "LongCat-Video"
    component_paths = {
        "dit_original_ckpt": root / "base_model",
        "t5_original_ckpt": shared / "text_encoder",
        "t5_tokenizer_path": shared / "tokenizer",
        "vae_path": shared / "vae" / "diffusion_pytorch_model.safetensors",
        "audio_encoder_path": root / "whisper-large-v3",
        "vocal_separator_path": root / "vocal_separator" / "Kim_Vocal_2.onnx",
    }
    deployment_config = dict(deployment_config)
    for key, default_path in component_paths.items():
        path = deployment_config.get(key)
        deployment_config[key] = str(default_path if path is None else path)

    dit_path = Path(deployment_config["dit_original_ckpt"])
    model_config = read_config(dit_path / "config.json")
    if model_config.get("_class_name") != "LongCatVideoAvatarTransformer3DModel" or model_config["audio_prenorm"] or (dit_path / "quantization_config.json").is_file():
        raise ValueError(f"Expected a LongCat-Video-Avatar 1.6 BF16 checkpoint at {dit_path}")
    vae_config = read_config(Path(deployment_config["vae_path"]).with_name("config.json"))

    nag_defaults = {
        "enable_nag": False,
        "nag_scale": 16.0,
        "nag_tau": 3.5,
        "nag_alpha": 0.65,
        "nag_sigma_end": 0.9,
    }
    model_config.update(
        vae_scale_factor=2 ** (len(vae_config["dim_mult"]) - 1),
        vae_latents_mean=vae_config["latents_mean"],
        vae_latents_std=vae_config["latents_std"],
        sample_shift=read_config(root / "scheduler" / "scheduler_config.json")["shift"],
        infer_steps=8,
        fps=25,
        mix_steps=4,
        mix_alpha=1.0,
        attn_type="flash_attn3",
        audio_vocal_separation=True,
        request_defaults={"num_frames": 93, **nag_defaults},
    )
    config = merge_config(model_config, deployment_config)
    defaults = config["request_defaults"]
    for name in (*nag_defaults, "nag_negative_prompt"):
        if name in defaults and defaults[name] is None:
            raise ValueError(f"request_defaults.{name} cannot be null")
    _validate_config(config)
    return config


def _validate_config(config):
    if type(config["infer_steps"]) is not int or config["infer_steps"] != 8 or config["fps"] != 25:
        raise ValueError("LongCat-Video-Avatar 1.6 uses 8 distillation steps and 25 fps")
    mix_steps, mix_alpha = config["mix_steps"], config["mix_alpha"]
    if type(mix_steps) is not int or not 1 <= mix_steps <= config["infer_steps"]:
        raise ValueError("mix_steps must be an integer in [1, 8]")
    if type(mix_alpha) not in (int, float) or not 0 <= mix_alpha <= 1:
        raise ValueError("mix_alpha must be a number in [0, 1]")
    if config.get("dit_quantized") and (config.get("dit_quant_scheme") != "fp8-sgl" or not config.get("dit_quantized_ckpt") or not config.get("premerge_lora")):
        raise ValueError("LongCat FP8 requires dit_quant_scheme=fp8-sgl, dit_quantized_ckpt and premerge_lora=true")
    for key in ("enable_cfg", "t5_quantized", "cpu_offload", "lazy_load", "unload_modules", "lora_configs", "model_variant"):
        if config.get(key):
            raise ValueError(f"LongCat-Video-Avatar distillation does not support {key}")
    if config.get("feature_caching", "NoCaching") != "NoCaching":
        raise ValueError("LongCat-Video-Avatar requires feature_caching=NoCaching")
    parallel = config.get("parallel") or {}
    if any(parallel.get(key, 1) != 1 for key in ("cfg_p_size", "tensor_p_size", "pp_size")):
        raise ValueError("LongCat-Video-Avatar supports sequence parallelism only")
    size = parallel.get("seq_p_size", 1)
    if type(size) is not int or size < 1 or config["num_heads"] % size:
        raise ValueError(f"parallel.seq_p_size must be a positive divisor of the {config['num_heads']} attention heads")
    if size > 1 and parallel.get("seq_p_attn_type", "ulysses") != "ulysses":
        raise ValueError("LongCat-Video-Avatar sequence parallelism requires parallel.seq_p_attn_type=ulysses")
    if parallel.get("seq_p_nvlink") and parallel.get("seq_p_quant_scheme") is not None:
        raise ValueError("LongCat-Video-Avatar quantized Ulysses communication requires seq_p_nvlink=false")
    if config["attn_type"] not in ("flash_attn2", "flash_attn3", "sage_attn2"):
        raise ValueError("LongCat-Video-Avatar attn_type must be flash_attn2, flash_attn3 or sage_attn2")
