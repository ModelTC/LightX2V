# SPDX-License-Identifier: Apache-2.0
"""BW1000 topology, load synchronization and resident-service warmup."""

from contextlib import contextmanager

attention_backends = ("flash_attn_hygon_dcu",)
supports_reference_precision = True


def configure(config: dict) -> None:
    if "hygon_all_to_all" in config:
        raise ValueError("Move hygon_all_to_all to parallel.hygon_all_to_all in the MAGI-2 configuration")
    mode = (config.get("parallel") or {}).get("hygon_all_to_all", "flat")
    if mode not in ("flat", "split", "packed", "hybrid", "kv"):
        raise ValueError("parallel.hygon_all_to_all must be flat, split, packed, hybrid or kv")


def parallel_kv_heads(config: dict, seq_p_size: int, num_kv: int) -> int:
    # SP16 shares each KV head between two consecutive ranks.
    sp16 = config["attn_type"] == "flash_attn_hygon_dcu" and seq_p_size == 16 and num_kv == 8
    parallel = config.get("parallel") or {}
    if parallel.get("hygon_all_to_all", "flat") != "flat":
        if not sp16 or parallel["ep_size"] != 16:
            raise ValueError("MAGI-2 hierarchical exchange requires flash_attn_hygon_dcu and SP=EP=16")
        if parallel.get("seq_p_quant_scheme") or parallel.get("ep_quant_scheme"):
            raise ValueError("MAGI-2 hierarchical exchange requires unquantized SP and EP communication")
    return seq_p_size if sp16 else num_kv


@contextmanager
def _model_load_stage(self):
    mode = (self.config.get("parallel") or {}).get("hygon_all_to_all", "flat")
    if mode != "flat":
        from .kernels import register_exchange

        # Create collectives before rank-specific model loading can fail.
        if self.sp_group is None or self.sp_group is not self.ep_group:
            raise ValueError("Hierarchical exchange requires a shared SP/EP group")
        register_exchange(self.sp_group, mode)

    if self.world_size == 1 or not self.config.get("magi2_hygon_pin_experts", False):
        with self._sync_stage("load_model"):
            yield
        return

    # Host registration may exceed the RCCL watchdog. Exchange status through the CPU store.
    from lightx2v.common.offload.shared_weight_coordinator import coordinate_rank_local_error

    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    coordinate_rank_local_error("MAGI-2 load_model", error)


def _warmup_rounds(self) -> int:
    return 1 if self.config.get("magi2_warmup_request_shape", False) else len(self._WARMUP_SHAPES)


def _warmup_shape(self, warmup_index: int):
    if not self.config.get("magi2_warmup_request_shape", False):
        return (*self._WARMUP_SHAPES[warmup_index], ())

    from lightx2v.common.request import get_input_value
    from lightx2v.models.networks.magi2.output_spec import MAGI2_FPS

    resolution = get_input_value(self.config, "resolution", "720p")
    aspect_ratio = get_input_value(self.config, "aspect_ratio", "16:9")
    fps = get_input_value(self.config, "fps", MAGI2_FPS)
    seconds = float(get_input_value(self.config, "seconds", 10.0))
    # Explicit geometry overrides a nested default size, as in create_input_info.
    if "resolution" in self.config or "aspect_ratio" in self.config:
        size = self.config.get("size")
    else:
        size = get_input_value(self.config, "size", [])
    return resolution, aspect_ratio, fps, seconds, size
