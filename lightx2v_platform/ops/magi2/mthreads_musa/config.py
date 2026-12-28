# SPDX-License-Identifier: Apache-2.0
"""MATE operator and memory policy for official MAGI-2 checkpoints."""

EXTRA_ATTENTION_BACKENDS = ("mate_fp8",)
FP8_SCHEME = "fp8-mate"


def configure(config: dict) -> None:
    if config.get("single_shot_release"):
        if config["warmup"]:
            raise ValueError("single_shot_release requires warmup=false")
        config["unload_modules"] = True
    if config.get("dense_weight_sharding") and config.get("magi2_slot_graph"):
        raise ValueError("dense_weight_sharding cannot use magi2_slot_graph")
    if config.get("text_encoder_quant_scheme") == FP8_SCHEME:
        raise ValueError("fp8-mate is only supported for online DiT quantization")
    scheme = config.get("dit_quant_scheme")
    if scheme not in (None, "Default", FP8_SCHEME):
        raise ValueError("MAGI-2 on MUSA requires BF16 or online fp8-mate. Per-channel DiT scales are incompatible with MATE.")
    if scheme == FP8_SCHEME:
        if not config.get("dit_quantized", True):
            raise ValueError("fp8-mate requires dit_quantized=true")
        config["dit_quantized"] = True
        if config["use_compile"] and config.get("magi2_fullgraph"):
            raise ValueError("fp8-mate does not support magi2_fullgraph. Set use_compile=false for MUSA.")


def use_online_quantization(config: dict, component: str, scheme: str | None, index: str) -> bool:
    # Interleaving the two projections changes which rows share a block scale.
    # Only accept original BF16 rows, then quantize the final interleaved layout.
    if scheme == FP8_SCHEME:
        raise ValueError(f"Prequantized fp8-mate is unsupported at {index}. Use the original BF16 {component} checkpoint.")
    if component != "dit":
        return False
    if scheme is not None:
        raise ValueError(f"MUSA requires a BF16 DiT checkpoint, got {scheme!r} at {index}")
    return config.get("dit_quant_scheme") == FP8_SCHEME
