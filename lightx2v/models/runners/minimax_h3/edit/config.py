from pathlib import Path

from safetensors import safe_open


def resolve_prepared_weights(deployment_config):
    if deployment_config.get("model_variant") != "ref2av":
        raise ValueError("Prepared H3 reference weights require model_variant='ref2av'")
    if deployment_config.get("lora_configs"):
        raise ValueError("Prepared H3 reference weights use an offline merge. Put the adapters in premerged_loras.")
    model_path = Path(deployment_config["model_path"])
    checkpoint = model_path / deployment_config["dit_original_ckpt"]
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Prepared H3 reference checkpoint not found: {checkpoint}. Set dit_original_ckpt to the converted weights and adaln_cache_dir to the matching AdaLN cache directory.")
    if not deployment_config.get("use_adaln_cache"):
        raise ValueError("Prepared H3 reference weights require use_adaln_cache=true.")
    adapters = [(Path(adapter["path"]).name, float(adapter["strength"])) for adapter in deployment_config["premerged_loras"]]
    with safe_open(checkpoint, framework="pt", device="cpu") as source:
        metadata = source.metadata() or {}
    if metadata.get("original") != Path(deployment_config["hybrid_checkpoint"]).name or metadata.get("lora") != repr(adapters):
        raise ValueError(f"The base model or LoRA recipe in {checkpoint} differs from the selected config. Provide weights matching hybrid_checkpoint and premerged_loras.")
    cache_dir = model_path / Path(deployment_config["adaln_cache_dir"]).expanduser()
    return deployment_config | {"dit_original_ckpt": str(checkpoint), "adaln_cache_dir": str(cache_dir)}
