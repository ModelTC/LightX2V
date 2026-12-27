import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from lightx2v.common.ops.sparse import SparseTensor
from lightx2v.common.ops.sparse.plan import sparse_plan
from lightx2v.models.input_encoders.hf.trellis2.encoder import TrellisImageEncoder
from lightx2v.models.networks.trellis2.infer.shared_flow import SharedFlow, supports_shared_flow
from lightx2v.models.networks.trellis2.model import Trellis2FlowModel
from lightx2v.models.runners.base_runner import BaseRunner
from lightx2v.models.schedulers.trellis2.flow_euler import FlowEulerSampler
from lightx2v.utils.profiler import ProfilingContext4DebugL1
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v_platform.base.global_var import AI_DEVICE
from lightx2v_platform.ops.mesh import default_mesh_extension, export_textured_mesh, fill_mesh_holes
from lightx2v_platform.ops.sparse import get_trellis2_decoder, prepare_birefnet


@RUNNER_REGISTER("trellis2")
class Trellis2Runner(BaseRunner):
    """Image-to-3D sampling, shape/texture decoding and upstream mesh export."""

    def init_modules(self):
        self.device = torch.device(AI_DEVICE)
        root = Path(self.config["model_path"])
        self.pipeline_config = json.loads((root / "pipeline.json").read_text())["args"]
        self.models = {}
        for name in (
            "sparse_structure_flow_model",
            "sparse_structure_decoder",
            "shape_slat_flow_model_512",
            "shape_slat_decoder",
            "tex_slat_flow_model_512",
            "tex_slat_decoder",
            "shape_slat_flow_model_1024",
            "tex_slat_flow_model_1024",
        ):
            relative = self.pipeline_config["models"][name]
            prefix = "microsoft/TRELLIS-image-large/"
            path = Path(self.config.get("base_model_path", root / "base")) / relative[len(prefix) :] if relative.startswith(prefix) else root / relative
            self.models[name] = Trellis2FlowModel.load_component(path, self.device, self.config)
        self.encoder = TrellisImageEncoder(
            self.config.get("dino_model_path", root / "dinov3"), self.config.get("rembg_model_path", root / "rembg"), self.device, deform_conv_backend=self.config["deform_conv_backend"]
        )
        if self.config.get("trellis2_optimize", True):
            self.encoder.rembg = prepare_birefnet(self.encoder.rembg)
        self.samplers = {stage: FlowEulerSampler(**self.pipeline_config[f"{stage}_sampler"]["args"]) for stage in ("sparse_structure", "shape_slat", "tex_slat")}

    def _sample(self, stage, model, noise, cond, sampler_params=None, plan=None, **kwargs):
        params = self.pipeline_config[f"{stage}_sampler"]["params"] | (sampler_params or {})
        if plan is not None and supports_shared_flow(model, noise, **cond):
            cond = {key: value.to(model.weights.dtype) for key, value in cond.items()}
            model = SharedFlow(model, plan)
        return self.samplers[stage].sample(model, noise, **cond, **params, **kwargs)

    def _normalization(self, stage):
        values = self.pipeline_config[f"{stage}_normalization"]
        return (torch.tensor(values[key], device=self.device)[None] for key in ("std", "mean"))

    def _shape(self, cond, model, coords, sampler_params=None, plan=None):
        noise = SparseTensor(torch.randn(coords.shape[0], model.in_channels).to(self.device), coords)
        shape = self._sample("shape_slat", model, noise, cond, sampler_params=sampler_params, plan=plan)
        std, mean = self._normalization("shape_slat")
        return shape * std + mean

    def _cascade(self, cond_512, cond_1024, coords, resolution, max_num_tokens, sampler_params=None):
        shape = self._shape(cond_512, self.models["shape_slat_flow_model_512"], coords, sampler_params)
        hr_coords = self.models["shape_slat_decoder"].upsample(shape, upsample_times=4)
        while True:
            quantized = torch.cat([hr_coords[:, :1], ((hr_coords[:, 1:] + 0.5) / 512 * (resolution // 16)).int()], dim=1)
            coords = quantized.unique(dim=0)
            if coords.shape[0] < max_num_tokens or resolution == 1024:
                break
            resolution -= 128
        return self._shape(cond_1024, self.models["shape_slat_flow_model_1024"], coords, sampler_params), resolution

    @torch.inference_mode()
    @ProfilingContext4DebugL1("Run Pipeline")
    def run_pipeline(self, input_info):
        mode = input_info.pipeline_type or self.pipeline_config.get("default_pipeline_type", "1024_cascade")
        plan = get_trellis2_decoder() if mode == "512" and self.config.get("trellis2_optimize", True) else None
        with Image.open(input_info.image_path) as source:
            image = source.copy()
        with torch.autocast(self.device.type, enabled=False):
            if input_info.preprocess_image:
                image = self.encoder.preprocess(image)
            torch.manual_seed(input_info.seed)
            cond_512 = self.encoder(image, resolution=512, preprocess=False)
            cond_1024 = self.encoder(image, resolution=1024, preprocess=False) if mode != "512" else None
            structure_flow = self.models["sparse_structure_flow_model"]
            noise = torch.randn(1, structure_flow.in_channels, *([structure_flow.resolution] * 3)).to(self.device)
            structure = self._sample("sparse_structure", structure_flow, noise, cond_512, sampler_params=input_info.sparse_structure_sampler_params, plan=plan)
            decoded = self.models["sparse_structure_decoder"](structure) > 0
            target = 64 if mode == "1024" else 32
            if decoded.shape[2] != target:
                ratio = decoded.shape[2] // target
                decoded = F.max_pool3d(decoded.float(), ratio, ratio) > 0.5
            coords = torch.argwhere(decoded)[:, [0, 2, 3, 4]].int()
            if coords.shape[0] == 0:
                raise ValueError("Sparse structure decoder produced no active coordinates")
            if mode in ("1024_cascade", "1536_cascade"):
                shape, resolution = self._cascade(cond_512, cond_1024, coords, 1024 if mode == "1024_cascade" else 1536, input_info.max_num_tokens, input_info.shape_slat_sampler_params)
            else:
                resolution = int(mode)
                shape = self._shape(cond_512 if mode == "512" else cond_1024, self.models[f"shape_slat_flow_model_{resolution}"], coords, input_info.shape_slat_sampler_params, plan=plan)
            shape_std, shape_mean = self._normalization("shape_slat")
            shape_condition = (shape - shape_mean) / shape_std
            texture_flow = self.models["tex_slat_flow_model_512" if mode == "512" else "tex_slat_flow_model_1024"]
            noise = shape.replace(torch.randn(shape.coords.shape[0], texture_flow.in_channels - shape.feats.shape[1]).to(self.device))
            texture = self._sample("tex_slat", texture_flow, noise, cond_512 if mode == "512" else cond_1024, concat_cond=shape_condition, sampler_params=input_info.tex_slat_sampler_params, plan=plan)
            texture_std, texture_mean = self._normalization("tex_slat")
            texture = texture * texture_std + texture_mean
            decoder = self.models["shape_slat_decoder"]
            decoder.resolution = resolution
            with sparse_plan(plan):
                meshes, subdivisions = decoder(shape, return_subs=True)
                voxels = self.models["tex_slat_decoder"](texture, guide_subs=subdivisions) * 0.5 + 0.5
        vertices, faces = fill_mesh_holes(*meshes[0])
        result = dict(
            vertices=vertices,
            faces=faces,
            texture_coords=voxels.coords.cpu(),
            texture_attrs=voxels.feats.float().cpu(),
            resolution=torch.tensor(resolution),
            voxel_size=torch.tensor(1 / resolution),
            origin=torch.tensor([-0.5] * 3),
            voxel_shape=torch.tensor([*voxels.shape, *voxels.spatial_shape]),
            pbr_layout=torch.tensor([[0, 3], [3, 4], [4, 5], [5, 6]]),
        )
        if input_info.save_result_path:
            self.save_result(result, input_info)
        return result

    def save_result(self, result, input_info):
        path = Path(input_info.save_result_path)
        if not path.suffix:
            path = path.with_suffix(".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".npz":
            np.savez(path, **{name: value.numpy() for name, value in result.items()})
        elif path.suffix == ".glb":
            export_textured_mesh(result, path, decimation_target=input_info.decimation_target, texture_size=input_info.texture_size, remesh=input_info.remesh)
        elif path.suffix == ".ply":
            import trimesh

            trimesh.Trimesh(vertices=result["vertices"].numpy(), faces=result["faces"].numpy(), process=False).export(path)
        else:
            raise ValueError("TRELLIS outputs must use .npz, .glb or .ply")
        input_info.save_result_path = str(path)
        self.record_output("mesh" if path.suffix != ".npz" else "predictions", path)

    def get_output_extension(self, input_info):
        return default_mesh_extension()

    def close(self):
        if hasattr(self, "models"):
            self.models.clear()
        self.encoder = None
        super().close()
