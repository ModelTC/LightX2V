"""Resolve the released singing architecture without importing GPU libraries."""

import math
from pathlib import Path

import yaml

from lightx2v.utils.set_config import merge_config


def load_config(deployment_config):
    deployment = dict(deployment_config)
    if deployment.get("task", None) is None:
        deployment["task"] = "a2a"
    root = Path(deployment["model_path"]).expanduser().resolve()
    metadata = (root / Path(deployment.get("yingmusic_config", "YingMusic-SVC.yml")).expanduser()).resolve()
    architecture = yaml.safe_load(metadata.read_text())
    p = architecture["model_params"]
    d, lr, spec = p["DiT"], p["length_regulator"], architecture["preprocess_params"]
    expected = {
        "hidden_dim": 768,
        "num_heads": 12,
        "depth": 17,
        "in_channels": 128,
        "final_layer_type": "mlp",
        "time_as_token": False,
        "style_as_token": False,
        "uvit_skip_connection": True,
        "is_causal": False,
        "long_skip_connection": False,
        "zero_prompt_speech_token": False,
        "style_condition": True,
    }
    if any(d[k] != v for k, v in expected.items()):
        raise ValueError("Expected the released YingMusic-SVC full DiT architecture")
    if spec["sr"] != 44100 or spec["spect_params"]["hop_length"] != 512 or spec["spect_params"]["n_mels"] != 128:
        raise ValueError("YingMusic requires 44.1 kHz, 128 mel bins and hop 512")
    if not lr["use_style_residual"] or not lr["f0_condition"] or lr["is_discrete"] or lr["vector_quantize"]:
        raise ValueError("YingMusic requires continuous content and F0 style residuals")
    config = merge_config({"architecture": architecture}, deployment)
    for key, default in {
        "dit_original_ckpt": "YingMusic-SVC-full.pt",
        "vocoder_path": "vocoder",
        "whisper_path": "whisper",
        "rmvpe_path": "rmvpe.pt",
        "campplus_path": "campplus_cn_common.bin",
    }.items():
        path = (root / Path(config.get(key, default)).expanduser()).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Missing {key}: {path}")
        config[key] = str(path)
    config["yingmusic_config"] = str(metadata)
    for key in ("cpu_offload", "use_compile", "warmup"):
        config.setdefault(key, False)
    config.setdefault("offload_granularity", "block")
    for key in ("lazy_load", "dit_quantized", "unload_modules", "enable_reuse", "shared_cpu_weights", "cpu_offload_numa", "cpu_offload_block_contiguous", "use_cuda_graph"):
        if config.get(key, False):
            raise ValueError(f"YingMusic does not support {key}")
    if config.get("lora_path", None) or config.get("adapter_path", None) or config.get("disagg_mode", None):
        raise ValueError("Use lora_configs for a single YingMusic adapter. Disaggregation is unsupported.")
    adapters = config.get("lora_configs", [])
    if not isinstance(adapters, list) or len(adapters) > 1:
        raise ValueError("YingMusic lora_configs accepts at most one adapter")
    if adapters:
        adapter = adapters[0]
        if not isinstance(adapter, dict) or not isinstance(adapter.get("path"), str) or not adapter["path"] or set(adapter) - {"path", "strength"}:
            raise ValueError("Expected a YingMusic adapter path and optional strength")
        path = (root / Path(adapter["path"]).expanduser()).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Missing YingMusic adapter: {path}")
        strength = adapter.get("strength", 1.0)
        if type(strength) not in (int, float) or not math.isfinite(strength):
            raise ValueError("YingMusic LoRA strength must be a finite number")
        config["lora_configs"] = [{"path": str(path), "strength": strength}]
    if config.get("feature_caching", "NoCaching") != "NoCaching":
        raise ValueError("YingMusic does not support approximate feature caching")
    if config["cpu_offload"] and config["offload_granularity"] != "block":
        raise ValueError("YingMusic CPU offload uses block granularity")
    parallel = config.get("parallel", {})
    if parallel.get("tensor_p_size", 1) not in (1, 2) or any(parallel.get(k, 1) != 1 for k in ("cfg_p_size", "seq_p_size", "pp_size")):
        raise ValueError("YingMusic supports single-device or tensor_p_size=2")
    if config.get("warmup_requests", []):
        config_path = deployment.get("config_json", None)
        directory = Path(config_path).resolve().parent if config_path is not None else Path.cwd()
        requests = []
        for request in config["warmup_requests"]:
            item = dict(request)
            for key in ("source_audio", "reference_audio"):
                item[key] = str((directory / Path(item[key]).expanduser()).resolve())
            requests.append(item)
        config["warmup_requests"] = requests
    return config
