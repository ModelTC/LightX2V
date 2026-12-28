# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 deployment and request handling on Cambricon MLUs."""

import os
import weakref

weight_layouts = ("stacked",)


def configure(config):
    from lightx2v_platform.registry_factory import PLATFORM_ATTN_WEIGHT_REGISTER

    stacked = config.get("weight_layout") == "stacked"
    workers = config.get("magi2_direct_io_workers", 0)
    if type(workers) is not int or workers < 0:
        raise ValueError("magi2_direct_io_workers must be a non-negative integer")
    if not stacked:
        if workers or config.get("magi2_pack_experts") or config.get("magi2_block_resident_gb"):
            raise ValueError("MLU prefetch and expert offload require weight_layout=stacked")
        return
    # As on MUSA, the common flash_attn3 path binds the platform flash_with_sinks kernel.
    if config["attn_type"] != "flash_attn3" or not hasattr(PLATFORM_ATTN_WEIGHT_REGISTER.get("mlu_flash_attn"), "apply_with_lse"):
        raise ValueError("Stacked MAGI-2 requires mlu_flash_attn with apply_with_lse")
    if config.get("dit_quantized") or config.get("dit_quant_scheme") not in (None, "Default") or config.get("use_compile") or config.get("magi2_slot_graph") or config.get("token_chunk_size"):
        raise ValueError("Stacked MAGI-2 requires eager BF16 inference without token_chunk_size")
    if workers and config["cpu_offload"] and not config.get("magi2_pin_cpu_weights", config.get("pin_cpu_memory", True)):
        raise ValueError("Direct checkpoint prefetch requires pinned offload weights to release temporary shared mappings")
    chunk = config.get("moe_chunk_size", 0)
    if type(chunk) is not int or chunk < 0:
        raise ValueError("moe_chunk_size must be a non-negative integer")


def parallel_kv_heads(config, seq_p_size, num_kv):
    parallel = config.get("parallel") or {}
    stacked = config.get("weight_layout") == "stacked"
    if parallel.get("shard_linear") and (not stacked or seq_p_size == 1 or (config["cpu_offload"] and config["offload_granularity"] != "block")):
        raise ValueError("shard_linear requires weight_layout=stacked, seq_p_size > 1 and resident weights or block offload")
    if stacked:
        if config.get("magi2_direct_io_workers") and seq_p_size > int(os.environ.get("LOCAL_WORLD_SIZE", seq_p_size)):
            raise ValueError("Shared checkpoint prefetch requires a node-local sequence parallel group")
        if parallel.get("seq_p_attn_type", "ulysses") != "ulysses" or parallel.get("ep_size", seq_p_size) != seq_p_size:
            raise ValueError("Grouped MAGI-2 requires the same Ulysses SP and EP group")
        if any(parallel.get(k) for k in ("ep_quant_scheme", "seq_p_quant_scheme", "ep_chunk_size", "sp_head_chunk")):
            raise ValueError("Stacked MAGI-2 uses unquantized, unchunked SP and EP communication")
    return num_kv


def load_model(runner):
    if runner.config.get("weight_layout") != "stacked":
        runner._load_dit()
        runner._load_text_encoder()
        runner._load_vaes()
        return

    from .text import MluJointQwen35Encoder

    runner._load_dit()
    runner.text_encoder = MluJointQwen35Encoder(
        checkpoint_dir=runner.config["text_encoder_ckpt"],
        device=runner.device,
        param_dtype=runner.param_dtype,
        cpu_offload=bool(runner.config.get("text_encoder_cpu_offload", True)),
        quant_scheme=runner.config.get("text_encoder_quant_scheme"),
        pin_cpu_weights=runner.config.get("pin_cpu_memory", True),
        direct_io_workers=runner.config.get("magi2_direct_io_workers", 0),
        text_cache_size=int(runner.config.get("magi2_text_cache_size", 0)),
        host_group=runner.host_group,
    )
    runner._load_vaes()
    if runner.config.get("magi2_block_resident_gb") and runner._is_video_decode_rank:
        runner._stages = BlockOffloadStages(runner)


class BlockOffloadStages:
    """Release the temporary DiT slots before the standard video decoder runs."""

    def __init__(self, runner):
        self.runner = weakref.proxy(runner)

    def encode_text(self, prompt, groups, sparse_lengths):
        return self.runner._encode_text(prompt, groups, sparse_lengths)

    def load_dit(self, text_embeds):
        return text_embeds

    def load_decoder(self, video_decoder, video_grid_5d, audio_latents):
        self.runner.model.release_block_buffers()
        return video_grid_5d, audio_latents
