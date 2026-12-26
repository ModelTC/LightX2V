# Copyright (c) Meta Platforms, Inc. and affiliates.
# See lightx2v/models/networks/vggt/LICENSE.txt.
# ViT layer portions retain the Apache-2.0 licensing of the source implementation.

from pathlib import Path

import torch

from lightx2v.common.ops.conv.conv2d import Conv2dWeightTemplate
from lightx2v.common.ops.mm.mm_weight import MMWeightTemplate
from lightx2v.models.networks.base_model import BaseTransformerModel
from lightx2v.models.networks.vggt.infer.transformer_infer import VGGTTransformerInfer
from lightx2v.models.networks.vggt.weights.transformer_weights import VGGTWeights


class VGGTModel(BaseTransformerModel):
    """Connect checkpoint loading to explicit VGGT inference."""

    def __init__(self, config, device):
        super().__init__(config["model_path"], config, device, model_type="vggt")
        self._init_infer_class()
        self.weights = self.load_vggt(self.model_path, self.device)
        self._init_infer()

    def _init_infer_class(self):
        self.transformer_infer_class = VGGTTransformerInfer

    def _init_infer(self):
        self.transformer_infer = self.transformer_infer_class()

    def load_vggt(self, model_path, device):
        checkpoint = Path(model_path) / "model.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = {key: value for (key, value) in state.items() if key != "aggregator.patch_embed.mask_token"}
        model = VGGTWeights()
        state = {key: value.to(device) for key, value in state.items()}
        # Preserve the existing BF16 matrix weights and FP32 heads/norms.
        for _, op in model.aggregator.named_weight_leaves():
            if isinstance(op, (MMWeightTemplate, Conv2dWeightTemplate)):
                for name in (op.weight_name, op.bias_name):
                    if name is not None:
                        state[name] = state[name].to(torch.bfloat16)
        model.load(state)
        for name, value in (("_resnet_mean", [0.485, 0.456, 0.406]), ("_resnet_std", [0.229, 0.224, 0.225])):
            setattr(model.aggregator, name, torch.tensor(value, device=device).reshape(1, 1, 3, 1, 1))
        return model

    @torch.no_grad()
    def infer(self, images, query_points=None):
        return self.transformer_infer.infer(self.weights, images, query_points)

    def __call__(self, images, query_points=None):
        return self.infer(images, query_points)
