"""Launch few-step T2I LoRA training for Z-Image-Turbo."""

import os

import torch
import torch.distributed as dist

from lightx2v_rl.models.z_image_turbo import ZImageTurbo
from lightx2v_rl.rewards import responses_api
from lightx2v_rl.training.image_fewstep import train_prompt_groups
from lightx2v_rl.training.tracking import image_swanlab


def run_training(config, fewstep):
    if config.reward.unifiedreward_backend == "responses" and config.reward.unifiedreward_weight:
        responses_api.preflight()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if local_world_size > torch.cuda.device_count():
        raise RuntimeError("Z-Image-Turbo requires one CUDA GPU per local worker.")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Z-Image-Turbo training requires native CUDA BF16 support.")
    if world_size > 1:
        dist.init_process_group("nccl")
    try:
        rank = dist.get_rank() if world_size > 1 else 0
        with image_swanlab(config, rank) as monitor:
            train_prompt_groups(config, fewstep, device, rank, world_size, monitor=monitor, model_factory=ZImageTurbo)
    finally:
        if world_size > 1:
            dist.destroy_process_group()
