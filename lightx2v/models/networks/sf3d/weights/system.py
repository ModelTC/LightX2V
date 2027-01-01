# Source port; attribution and licensing: see LICENSE.md and THIRD_PARTY_LICENSES.txt.
from dataclasses import dataclass, field

import torch
from jaxtyping import Float
from texture_baker import TextureBaker
from torch import Tensor

from .backbone import TwoStreamInterleaveTransformer
from .camera import LinearCameraEmbedder
from .config import BaseModule
from .image import DINOV2SingleImageTokenizer
from .image_estimator import ClipBasedHeadEstimator
from .isosurface import MarchingTetrahedraWeights
from .network import MaterialMLP, PixelShuffleUpsampleNetwork
from .triplane import TriplaneLearnablePositionalEmbedding


class SF3D(BaseModule):
    @dataclass
    class Config(BaseModule.Config):
        tets_path: str
        cond_image_size: int
        isosurface_resolution: int
        isosurface_threshold: float = 10.0
        radius: float = 1.0
        background_color: list[float] = field(default_factory=lambda: [0.5, 0.5, 0.5])
        default_fovy_deg: float = 40.0
        default_distance: float = 1.6
        camera_embedder: dict = field(default_factory=dict)
        image_tokenizer: dict = field(default_factory=dict)
        tokenizer: dict = field(default_factory=dict)
        backbone: dict = field(default_factory=dict)
        post_processor: dict = field(default_factory=dict)
        decoder: dict = field(default_factory=dict)
        image_estimator: dict = field(default_factory=dict)

    cfg: Config

    @property
    def device(self):
        return next(self.parameters()).device

    def configure(self):
        self.image_tokenizer = DINOV2SingleImageTokenizer(self.cfg.image_tokenizer)
        self.tokenizer = TriplaneLearnablePositionalEmbedding(self.cfg.tokenizer)
        self.camera_embedder = LinearCameraEmbedder(self.cfg.camera_embedder)
        self.backbone = TwoStreamInterleaveTransformer(self.cfg.backbone)
        self.post_processor = PixelShuffleUpsampleNetwork(self.cfg.post_processor)
        self.decoder = MaterialMLP(self.cfg.decoder)
        self.image_estimator = ClipBasedHeadEstimator(self.cfg.image_estimator)
        self.bbox: Float[Tensor, "2 3"]
        self.register_buffer("bbox", torch.as_tensor([[-self.cfg.radius, -self.cfg.radius, -self.cfg.radius], [self.cfg.radius, self.cfg.radius, self.cfg.radius]], dtype=torch.float32))
        self.isosurface_helper = MarchingTetrahedraWeights(self.cfg.isosurface_resolution, self.cfg.tets_path)
        self.baker = TextureBaker()
