# Source port; attribution and licensing: see LICENSE.md and THIRD_PARTY_LICENSES.txt.
from dataclasses import dataclass, field

import torch
from jaxtyping import Float
from texture_baker import TextureBaker
from torch import Tensor

from .config import BaseModule, find_class
from .isosurface import MarchingTetrahedraWeights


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
        camera_embedder_cls: str = ""
        camera_embedder: dict = field(default_factory=dict)
        image_tokenizer_cls: str = ""
        image_tokenizer: dict = field(default_factory=dict)
        tokenizer_cls: str = ""
        tokenizer: dict = field(default_factory=dict)
        backbone_cls: str = ""
        backbone: dict = field(default_factory=dict)
        post_processor_cls: str = ""
        post_processor: dict = field(default_factory=dict)
        decoder_cls: str = ""
        decoder: dict = field(default_factory=dict)
        image_estimator_cls: str = ""
        image_estimator: dict = field(default_factory=dict)

    cfg: Config

    @property
    def device(self):
        return next(self.parameters()).device

    def configure(self):
        self.image_tokenizer = find_class(self.cfg.image_tokenizer_cls)(self.cfg.image_tokenizer)
        self.tokenizer = find_class(self.cfg.tokenizer_cls)(self.cfg.tokenizer)
        self.camera_embedder = find_class(self.cfg.camera_embedder_cls)(self.cfg.camera_embedder)
        self.backbone = find_class(self.cfg.backbone_cls)(self.cfg.backbone)
        self.post_processor = find_class(self.cfg.post_processor_cls)(self.cfg.post_processor)
        self.decoder = find_class(self.cfg.decoder_cls)(self.cfg.decoder)
        self.image_estimator = find_class(self.cfg.image_estimator_cls)(self.cfg.image_estimator)
        self.bbox: Float[Tensor, "2 3"]
        self.register_buffer("bbox", torch.as_tensor([[-self.cfg.radius, -self.cfg.radius, -self.cfg.radius], [self.cfg.radius, self.cfg.radius, self.cfg.radius]], dtype=torch.float32))
        self.isosurface_helper = MarchingTetrahedraWeights(self.cfg.isosurface_resolution, self.cfg.tets_path)
        self.baker = TextureBaker()
