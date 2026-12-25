from contextlib import nullcontext

import torch
from sf3d.utils import default_cond_c2w

from lightx2v.models.networks.base_model import BaseTransformerModel
from lightx2v_platform.base.global_var import PLATFORM
from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER

from .infer.backbone import infer_transformer
from .infer.image import create_intrinsic_from_fov_deg
from .infer.system import generate_mesh, prepare_image
from .weights.loader import load_sf3d


class SF3DModel(BaseTransformerModel):
    def __init__(self, config, device):
        super().__init__(config["model_path"], config, device, model_type="sf3d")
        self.precision = getattr(PLATFORM_DEVICE_REGISTER[PLATFORM], "native_precision", nullcontext)
        self._init_infer_class()
        self._init_weights()
        self._init_infer()

    def _init_infer_class(self):
        self.transformer_infer = infer_transformer

    def _init_weights_impl(self, weight_dict=None):
        if weight_dict is not None:
            raise NotImplementedError("SF3D loads its native checkpoint through model_path")
        self.weights = load_sf3d(self.config, self.device)

    def _init_infer(self):
        cfg = self.weights.cfg
        self.camera_c2w = default_cond_c2w(cfg.default_distance).to(self.device)
        intrinsic, normalized = create_intrinsic_from_fov_deg(cfg.default_fovy_deg, cfg.cond_image_size, cfg.cond_image_size)
        self.intrinsic = intrinsic.to(self.device)
        self.intrinsic_normalized = normalized.to(self.device)

    @torch.no_grad()
    def infer(self, inputs):
        return self.transformer_infer(self.weights.backbone, **inputs)

    _infer_cond_uncond = infer

    def _seq_parallel_pre_process(self, pre_infer_out):
        raise NotImplementedError("SF3D supports single-device inference only")

    def _seq_parallel_post_process(self, x):
        raise NotImplementedError("SF3D supports single-device inference only")

    @torch.no_grad()
    def generate(self, image, bake_resolution=1024):
        mask, rgb = prepare_image(self.weights, image)
        batch = {
            "rgb_cond": rgb[None],
            "mask_cond": mask[None],
            "c2w_cond": self.camera_c2w.view(1, 1, 4, 4),
            "intrinsic_cond": self.intrinsic.view(1, 1, 3, 3),
            "intrinsic_normed_cond": self.intrinsic_normalized.view(1, 1, 3, 3),
        }
        with self.precision():
            meshes, materials = generate_mesh(self.weights, batch, bake_resolution, self.infer)
        return meshes[0], materials
