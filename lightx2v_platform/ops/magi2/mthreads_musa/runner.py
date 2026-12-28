# SPDX-License-Identifier: Apache-2.0
from ..runner import _run_and_sync, _save_on_main, create_host_group, load_model

__all__ = ["_run_and_sync", "_save_on_main", "configure", "create_host_group", "load_model"]

supports_dense_weight_sharding = True


def configure(config: dict) -> None:
    if config.get("text_encoder_quant_scheme") == "Default":
        config.pop("text_encoder_quant_scheme")
    if config.get("weight_auto_quant"):
        raise ValueError("MAGI-2 on MUSA requires offline weights. Disable weight_auto_quant.")
    for component in ("dit", "text_encoder"):
        if config.get(f"{component}_quant_scheme") not in (None, "Default", "fp8-triton") or config.get(f"{component}_fp8_activation_qmax") is not None:
            raise ValueError(f"Unsupported MAGI-2 {component} checkpoint on MUSA. Use BF16 or per-channel FP8.")
