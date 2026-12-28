# SPDX-License-Identifier: Apache-2.0
"""Host collectives and per-request model residency for MAGI-2 on MUSA."""

from __future__ import annotations

import ctypes
import gc
import weakref

import torch
import torch.distributed as dist

from lightx2v_platform.base.global_var import AI_DEVICE


def configure(config: dict) -> None:
    if config.get("single_shot_release"):
        config["unload_modules"] = True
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


def run_generation(runner, input_info):
    # Exchange completion or a local error before any worker attempts to save output.
    with runner._sync_stage("generation"):
        return runner._run_generation(input_info)


def save_output(runner, save):
    runner.broadcast_rank0_object(save, label="video output")


def _load_text_encoder(runner):
    # Finish pinning Qwen on rank 0 before other ranks allocate the DiT.
    with runner._sync_stage("text encoder loading"):
        runner._load_text_encoder(pin_cpu_weights=runner.config.get("text_encoder_pin_memory"))


def load_model(runner):
    if runner.config.get("lazy_load") or runner.config.get("unload_modules"):
        return StagedGeneration(runner)

    _load_text_encoder(runner)
    runner._load_dit(runner.config)
    runner._load_vaes()
    return None


def release_host_memory() -> None:
    """Release temporary heap allocations between staged model loads."""
    gc.collect()
    try:
        ctypes.CDLL(None).malloc_trim(0)
    except (AttributeError, OSError):
        pass


class StagedGeneration:
    """Load only the components needed for the current stage of an S5000 request."""

    def __init__(self, runner):
        from lightx2v.models.networks.magi2.checkpoint_io import resolve_magi2_arch_config

        self.runner = weakref.proxy(runner)
        self.arch = resolve_magi2_arch_config(runner.config["base_ckpt"], runner.config)

    def release(self) -> None:
        # Cancellation may interrupt any stage. Cleanup must not require a peer.
        runner = self.runner
        runner._close_models()
        runner.text_encoder = runner.model = runner.video_vae = runner.turbo_vae = runner.audio_vae = None
        release_host_memory()
        getattr(torch, AI_DEVICE).empty_cache()

    def load_text_encoder(self):
        _load_text_encoder(self.runner)

    def unload_text_encoder(self, text_embeds):
        with self.runner._sync_stage("text encoder unloading"):
            text_embeds = text_embeds.detach().cpu()
            self.release()
            return text_embeds

    def load_video_encoder(self):
        self.runner._load_video_vae(cpu_offload=bool(self.runner.config.get("vae_cpu_offload", True)))

    def _dit_config(self, seconds):
        config = self.runner.config
        by_duration = config.get("resident_blocks_by_seconds")
        if not by_duration:
            return config
        limits = sorted(by_duration, key=float)
        limit = next((key for key in limits if seconds <= float(key) + 1e-6), limits[-1])
        return {**config, "resident_blocks": by_duration[limit]}

    def load_dit(self, seconds, text_embeds):
        runner = self.runner
        with runner._sync_stage("DiT loading"):
            # Reference encoders already return CPU tensors.
            if runner.video_vae is not None or runner.audio_vae is not None:
                self.release()
            runner._load_dit(self._dit_config(seconds), arch_config=self.arch)
            runner.model.set_scheduler(runner.scheduler)
            return text_embeds.to(runner.device)

    def load_decoder(self, video_decoder, video_grid, audio_latents):
        runner = self.runner
        with runner._sync_stage("video decoder loading"):
            video_grid = video_grid.detach().cpu()
            audio_latents = audio_latents.detach().cpu() if runner.is_main_process and audio_latents is not None else None
            latents_path = runner.config.get("latents_save_path")
            if runner.is_main_process and latents_path:
                t_lat, h_lat, w_lat = video_grid.shape[2:]
                torch.save(
                    {
                        "video_latents": runner.scheduler.video_latents.detach().cpu(),
                        "audio_latents": audio_latents,
                        "t_lat": t_lat,
                        "h_lat": h_lat,
                        "w_lat": w_lat,
                    },
                    latents_path,
                )
            runner.scheduler.clear()
            self.release()
            if runner._is_video_decode_rank:
                if video_decoder == "turbo":
                    runner._load_turbo_vae()
                else:
                    runner._load_video_vae(cpu_offload=bool(runner.config.get("vae_cpu_offload", True)))
            return video_grid, audio_latents
