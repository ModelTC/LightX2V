"""Native motion checkpoint tensors and inference metadata."""

import torch

from .body_model import SkeletonWeights
from .hymotion_mmdit import HunyuanMotionMMDiT


def build_motion_mask(transformer, length):
    """Precompute the fixed motion window for the padded sequence."""
    window = round(transformer.narrowband_length)
    bounds = {None: (-length, length), "narrowband": (-window, window), "causal": (-length, 0)}
    if transformer.mask_mode not in bounds:
        raise ValueError(f"Unsupported mask mode: {transformer.mask_mode}")
    lower, upper = bounds[transformer.mask_mode]
    indices = torch.arange(length)
    offsets = indices[None, :] - indices[:, None]
    return torch.zeros(length, length).masked_fill((offsets < lower) | (offsets > upper), float("-inf"))


class HYMotionWeights(torch.nn.Module):
    def __init__(self, network_module_args, statistics, body_model_path, pipeline_config):
        super().__init__()
        self.motion_transformer = HunyuanMotionMMDiT(**network_module_args)
        self.null_vtxt_feat = torch.nn.Parameter(torch.randn(1, 1, network_module_args.get("vtxt_input_dim", 768)))
        self.null_ctxt_input = torch.nn.Parameter(torch.randn(1, 1, network_module_args.get("ctxt_input_dim", 4096)))
        self.special_game_vtxt_feat = torch.nn.Parameter(torch.randn(1, 1, network_module_args.get("vtxt_input_dim", 768)))
        self.special_game_ctxt_feat = torch.nn.Parameter(torch.randn(1, 1, network_module_args.get("ctxt_input_dim", 4096)))
        self.body_model = SkeletonWeights(body_model_path)
        mean, std = (tensor.float() for tensor in statistics)
        if mean.shape != std.shape or mean.shape != (network_module_args["input_dim"],):
            raise ValueError("HY-Motion normalization statistics must match the checkpoint input dimension")
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.output_mesh_fps = pipeline_config.get("output_mesh_fps", 30)
        self.train_frames = pipeline_config.get("train_frames", 360)
        self.register_buffer("motion_mask", build_motion_mask(self.motion_transformer, self.train_frames), persistent=False)
        self.enable_special_game_feat = pipeline_config.get("enable_special_game_feat", False)
        self.random_generator_on_gpu = pipeline_config.get("random_generator_on_gpu", True)
        self._noise_scheduler_cfg = pipeline_config.get("noise_scheduler_cfg", {"method": "euler"})
        self.validation_steps = pipeline_config.get("infer_noise_scheduler_cfg", {}).get("validation_steps", 50)
        self.text_guidance_scale = pipeline_config.get("test_cfg", {}).get("text_guidance_scale", 1)
        self.text_encoder_cfg = pipeline_config.get("text_encoder_cfg", {})
