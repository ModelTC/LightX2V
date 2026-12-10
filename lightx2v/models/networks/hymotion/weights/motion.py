"""Native motion checkpoint tensors and inference metadata."""

import torch

from .body_model import SkeletonWeights
from .loader import load_object


class HYMotionWeights(torch.nn.Module):
    def __init__(self, network_module, network_module_args, statistics, body_model_path, pipeline_config):
        super().__init__()
        self._network_module_args = dict(network_module_args)
        self.motion_transformer = load_object(network_module, network_module_args)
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
        self.uncondition_mode = pipeline_config.get("uncondition_mode", False)
        self.enable_ctxt_null_feat = pipeline_config.get("enable_ctxt_null_feat", False)
        self.enable_special_game_feat = pipeline_config.get("enable_special_game_feat", False)
        self.random_generator_on_gpu = pipeline_config.get("random_generator_on_gpu", True)
        self._noise_scheduler_cfg = pipeline_config.get("noise_scheduler_cfg", {"method": "euler"})
        self.validation_steps = pipeline_config.get("infer_noise_scheduler_cfg", {}).get("validation_steps", 50)
        self.text_guidance_scale = pipeline_config.get("test_cfg", {}).get("text_guidance_scale", 1)
        self.text_encoder_cfg = pipeline_config.get("text_encoder_cfg", {})
