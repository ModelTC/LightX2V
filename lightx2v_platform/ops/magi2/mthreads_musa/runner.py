# SPDX-License-Identifier: Apache-2.0
"""Host collectives and per-request model residency for MAGI-2 on MUSA."""

from __future__ import annotations

import ctypes
import gc
import weakref

import torch
import torch.distributed as dist

from lightx2v_platform.base.global_var import AI_DEVICE

supports_dense_weight_sharding = True


def configure(config: dict) -> None:
    if config.get("text_encoder_quant_scheme") == "Default":
        config.pop("text_encoder_quant_scheme")
    if config.get("weight_auto_quant"):
        raise ValueError("MAGI-2 on MUSA requires offline weights. Disable weight_auto_quant.")
    for component in ("dit", "text_encoder"):
        if config.get(f"{component}_quant_scheme") not in (None, "Default", "fp8-triton") or config.get(f"{component}_fp8_activation_qmax") is not None:
            raise ValueError(f"Unsupported MAGI-2 {component} checkpoint on MUSA. Use BF16 or per-channel FP8.")


def create_host_group(world_size: int):
    if world_size > 1 and dist.is_gloo_available():
        return dist.new_group(backend="gloo")
    return None


def _run_and_sync(runner, input_info):
    with runner._sync_stage("generation"):
        try:
            return runner._run_generation(input_info)
        finally:
            # Preview and fully loaded runners keep their components across requests.
            stages = getattr(runner, "_stages", None)
            if stages is not None:
                stages.release()


def _save_on_main(runner, save_output):
    runner.broadcast_rank0_object(save_output, label="video output")


def _load_text_encoder(runner):
    # Finish pinning Qwen on rank 0 before other ranks allocate the DiT.
    with runner._sync_stage("text encoder loading"):
        runner._load_text_encoder(pin_cpu_weights=runner.config.get("text_encoder_pin_memory"))


def load_model(runner):
    if runner.config.get("lazy_load") or runner.config.get("unload_modules"):
        from lightx2v.models.networks.magi2.checkpoint_io import resolve_magi2_arch_config

        runner.arch_config = resolve_magi2_arch_config(runner.config["base_ckpt"], runner.config)
        runner._stages = StagedGeneration(runner)
    else:
        _load_text_encoder(runner)
        runner._load_dit()
        runner._load_vaes()


class StagedGeneration:
    """Load only the components needed for the current stage of an S5000 request."""

    def __init__(self, runner):
        self.runner = weakref.proxy(runner)

    def release(self) -> None:
        # Cancellation may interrupt any stage. Cleanup must not require a peer.
        runner = self.runner
        runner._close_models()
        runner.text_encoder = runner.model = runner.video_vae = runner.turbo_vae = runner.audio_vae = None
        gc.collect()
        try:
            ctypes.CDLL(None).malloc_trim(0)
        except (AttributeError, OSError):
            pass
        getattr(torch, AI_DEVICE).empty_cache()

    def encode_text(self, prompt, groups, sparse_lengths):
        _load_text_encoder(self.runner)
        text_embeds = self.runner._encode_text(prompt, groups, sparse_lengths)
        with self.runner._sync_stage("text encoder unloading"):
            text_embeds = text_embeds.detach().cpu()
            self.release()
            return text_embeds

    def load_dit(self, text_embeds):
        runner = self.runner
        with runner._sync_stage("DiT loading"):
            # Reference encoders already return CPU tensors.
            if runner.video_vae is not None or runner.audio_vae is not None:
                self.release()
            runner._load_dit(arch_config=runner.arch_config)
            runner.model.set_scheduler(runner.scheduler)
            return text_embeds.to(runner.device)

    def load_decoder(self, video_decoder, video_grid, audio_latents):
        runner = self.runner
        with runner._sync_stage("video decoder loading"):
            video_grid = video_grid.detach().cpu()
            audio_latents = audio_latents.detach().cpu() if runner.is_main_process and audio_latents is not None else None
            runner.scheduler.clear()
            self.release()
            if runner._is_video_decode_rank:
                if video_decoder == "turbo":
                    runner._load_turbo_vae()
                else:
                    runner._load_video_vae()
            return video_grid, audio_latents
