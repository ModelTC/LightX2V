# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 deployment checks and the two-row C500 attention mesh."""

attention_backends = ("metax_flash_attn2",)
moe_backends = ("metax_mctlass_moe",)
supports_dense_weight_sharding = True


def configure(config: dict) -> None:
    if "ep_use_attn_mesh" in config:
        raise ValueError("Move ep_use_attn_mesh to parallel.ep_use_attn_mesh in the MAGI-2 configuration")
    for name in ("offload_sync_after_block", "vae_use_compile"):
        if name in config and not isinstance(config[name], bool):
            raise ValueError(f"{name} must be a boolean")
    if config.get("magi2_slot_graph") and (
        config["attn_type"] == "metax_flash_attn2" or config.get("moe_backend") == "metax_mctlass_moe" or config.get("offload_sync_after_block") or config.get("dense_weight_sharding")
    ):
        raise ValueError("magi2_slot_graph does not support MetaX FA2, MCTlass, block synchronization or dense sharding")


def parallel_kv_heads(config: dict, seq_p_size: int, num_kv: int) -> int:
    parallel = config.get("parallel") or {}
    mesh = parallel.get("ep_use_attn_mesh", False)
    if not isinstance(mesh, bool):
        raise ValueError("parallel.ep_use_attn_mesh must be a boolean")
    attn = config["attn_type"] == "metax_flash_attn2"
    paired = attn and seq_p_size == 2 * num_kv
    if mesh and (not paired or parallel.get("ep_size") != seq_p_size):
        raise ValueError("parallel.ep_use_attn_mesh needs paired MetaX attention with EP equal to SP")
    if mesh and (parallel.get("ep_chunk_size") or parallel.get("ep_quant_scheme")):
        raise ValueError("Two-stage EP requires unchunked, unquantized communication")
    if attn and parallel.get("seq_p_quant_scheme"):
        raise ValueError("MetaX FA2 requires unquantized SP communication")
    if config.get("moe_backend") == "metax_mctlass_moe":
        # Official MAGI-2 has 16 expert heads. Each C500 runs one head.
        if parallel.get("ep_size") != 16 or config.get("dit_quantized") or config.get("dit_quant_scheme") not in (None, "Default"):
            raise ValueError("metax_mctlass_moe requires BF16 and one expert head per rank")
    config["magi2_paired_kv"] = paired
    return 2 * num_kv if paired else num_kv


def _model_load_stage(self):
    if self.config.get("magi2_paired_kv"):
        import torch
        import torch.distributed as dist
        from torch.distributed.device_mesh import DeviceMesh

        # Ulysses stays within a row. Each column pairs ranks owning the same KV head.
        ranks = dist.get_process_group_ranks(self.sp_group)
        self.config["magi2_attn_mesh"] = DeviceMesh(self.device.type, torch.tensor(ranks, dtype=torch.int).view(2, -1), mesh_dim_names=("kv", "ulysses"))
    return self._sync_stage("load_model")
