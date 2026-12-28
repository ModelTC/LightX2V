# SPDX-License-Identifier: Apache-2.0
"""MUSA precision and memory policy for official MAGI-2 checkpoints."""


def configure(config: dict) -> None:
    if config.get("single_shot_release"):
        if config["warmup"]:
            raise ValueError("single_shot_release requires warmup=false")
        config["unload_modules"] = True
    if config.get("dense_weight_sharding") and config.get("magi2_slot_graph"):
        raise ValueError("dense_weight_sharding cannot use magi2_slot_graph")
    if config.get("weight_auto_quant"):
        raise ValueError("MAGI-2 on MUSA loads offline weights only. Disable weight_auto_quant.")
    if config.get("text_encoder_quant_scheme") == "Default":
        config.pop("text_encoder_quant_scheme")
    for component in ("dit", "text_encoder"):
        if config.get(f"{component}_quant_scheme") not in (None, "Default", "fp8-triton") or config.get(f"{component}_fp8_activation_qmax") is not None:
            raise ValueError(f"Unsupported MAGI-2 {component} checkpoint on MUSA. Use BF16 or per-channel FP8.")
