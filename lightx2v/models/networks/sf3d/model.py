import torch
from sf3d.utils import default_cond_c2w

from lightx2v.models.networks.base_model import BaseTransformerModel
from lightx2v_platform.ops.sf3d import create_ops

from .infer.backbone import infer_transformer
from .infer.image import create_intrinsic_from_fov_deg
from .infer.system import generate_mesh, prepare_image
from .weights.loader import load_sf3d


class SF3DModel(BaseTransformerModel):
    def __init__(self, config, device):
        super().__init__(config["model_path"], config, device, model_type="sf3d")
        self.ops = create_ops(device, config)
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
        intrinsic, normalized = create_intrinsic_from_fov_deg(cfg.default_fovy_deg, cfg.cond_image_size, cfg.cond_image_size)
        self.camera = {
            "c2w_cond": default_cond_c2w(cfg.default_distance).to(self.device).view(1, 1, 4, 4),
            "intrinsic_cond": intrinsic.to(self.device).view(1, 1, 3, 3),
            "intrinsic_normed_cond": normalized.to(self.device).view(1, 1, 3, 3),
        }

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
        with self.ops.precision():
            meshes, materials = generate_mesh(self.weights, rgb[None, None], mask[None, None], self.camera, bake_resolution, self.infer, self.ops)
        return meshes[0], materials
