# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License; see lightx2v/models/networks/trellis2/LICENSE.

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from lightx2v.common.ops.sparse import SparseConv3d
from lightx2v.common.ops.sparse.neighbor_map import NEIGHBOR_MAPS
from lightx2v.models.networks.base_model import BaseTransformerModel
from lightx2v.models.networks.trellis2.infer.transformer_infer import Trellis2TransformerInfer
from lightx2v.models.networks.trellis2.weights.transformer_weights import FlowWeights
from lightx2v.models.video_encoders.hf.trellis2.autoencoders.fdg_vae import FlexiDualGridVaeDecoder
from lightx2v.models.video_encoders.hf.trellis2.autoencoders.sparse_structure_vae import SparseStructureDecoder
from lightx2v.models.video_encoders.hf.trellis2.autoencoders.sparse_unet_vae import SparseUnetVaeDecoder


class Trellis2FlowModel(BaseTransformerModel):
    """Load released flow weights and connect the shared inference lifecycle."""

    def __init__(self, path, architecture, state, device, config, sparse):
        super().__init__(str(path), config, device, model_type="trellis2")
        self._init_infer_class()
        self._init_infer()
        self.weights = FlowWeights(architecture, sparse, config["attn_type"])
        self.weights.dtype = getattr(torch, architecture.get("dtype", "float32"))
        for _, op in self.weights.named_weight_leaves():
            for attr in ("weight_name", "bias_name"):
                name = getattr(op, attr, None)
                if name is not None:
                    dtype = self.weights.dtype if name.startswith("blocks.") and hasattr(op, "supports_nd_input") else torch.float32
                    state[name] = state[name].to(device=device, dtype=dtype)
            name = getattr(op, "tensor_name", None)
            if name is not None:
                state[name] = state[name].to(device=device, dtype=torch.float32)
        self.weights.load(state)
        for name in ("pos_emb", "rope_phases"):
            value = getattr(self.weights, name, None)
            if value is not None:
                setattr(self.weights, name, value.to(device))
        self.in_channels = self.weights.in_channels
        self.resolution = self.weights.resolution

    def _init_infer_class(self):
        self.transformer_infer_class = Trellis2TransformerInfer

    def _init_infer(self):
        self.transformer_infer = self.transformer_infer_class()

    @torch.no_grad()
    def infer(self, x, t, cond, **kwargs):
        method = self.transformer_infer.infer_sparse_flow if self.weights.sparse else self.transformer_infer.infer_dense_flow
        return method(self.weights, x, t, cond, **kwargs)

    def __call__(self, x, t, cond, **kwargs):
        return self.infer(x, t, cond, **kwargs)

    @classmethod
    def load_component(cls, path, device, config):
        path = Path(path)
        spec = json.loads(path.with_suffix(".json").read_text())
        state = load_file(str(path.with_suffix(".safetensors")))
        if spec["name"] in ("SparseStructureFlowModel", "SLatFlowModel"):
            return cls(path, spec["args"], state, device, config, sparse=spec["name"] == "SLatFlowModel")
        decoders = {"SparseStructureDecoder": SparseStructureDecoder, "FlexiDualGridVaeDecoder": FlexiDualGridVaeDecoder, "SparseUnetVaeDecoder": SparseUnetVaeDecoder}
        architecture = {k: v for k, v in spec["args"].items() if k not in {"use_checkpoint", "initialization", "use_fp16", "dtype"}}
        with torch.device("meta"):
            model = decoders[spec["name"]](**architecture)
        model.load_state_dict(state, strict=True, assign=True)
        model.eval().to(device).float()
        model.dtype = torch.float16 if spec["args"].get("use_fp16", False) else torch.float32
        matrix_types = (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d, torch.nn.ConvTranspose2d, torch.nn.ConvTranspose3d, torch.nn.Embedding, SparseConv3d)
        for name in ("blocks", "middle_block"):
            torso = getattr(model, name, None)
            if torso is not None:
                for child in torso.modules():
                    if isinstance(child, matrix_types):
                        child.to(dtype=model.dtype)
        for layer in model.modules():
            if isinstance(layer, SparseConv3d):
                layer.neighbor_map = NEIGHBOR_MAPS[config["neighbor_map"]]
                layer.backend = config["sparse_conv_backend"]
        return model
