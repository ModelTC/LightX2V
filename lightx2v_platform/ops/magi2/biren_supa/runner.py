# SPDX-License-Identifier: Apache-2.0
from ..runner import _run_and_sync, _save_on_main, create_host_group
from ..runner import load_model as load_staged_model
from . import online_expert_scheme

attention_backends = ("supa_sdpa",)
supports_dense_weight_sharding = True

__all__ = ["_run_and_sync", "_save_on_main", "configure", "create_host_group", "load_model"]


def configure(config: dict) -> None:
    if config.get("text_encoder_quant_scheme") == "Default":
        config.pop("text_encoder_quant_scheme")
    if config.get("text_encoder_quant_scheme") or config.get("dit_quant_scheme") not in (None, "Default", online_expert_scheme):
        raise ValueError("MAGI-2 on BR166M requires BF16 checkpoints. Only routed experts support online W8A16.")
    if config.get("dit_quant_scheme") == online_expert_scheme:
        config["dit_quantized"] = True
    if config["attn_type"] == "supa_sdpa":
        # Use the shared attention entry point with the SUPA flash_with_sinks kernel.
        config["attn_type"] = "flash_attn3"
    elif config["attn_type"] != "flash_attn3":
        raise ValueError("MAGI-2 on BR166M requires SUPA attention")
    parallel = config.get("parallel") or {}
    if parallel.get("seq_p_quant_scheme") or parallel.get("ep_quant_scheme"):
        raise ValueError("MAGI-2 on BR166M does not support quantized SP/EP communication")


def load_model(runner):
    from .compat import install

    install()
    load_staged_model(runner)
