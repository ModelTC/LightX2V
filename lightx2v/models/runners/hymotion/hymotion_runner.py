from pathlib import Path

import numpy as np
import torch

from lightx2v.models.networks.hymotion.infer.post_infer import construct_smpl_data_dict
from lightx2v.models.networks.hymotion.model import HYMotionModel
from lightx2v.models.runners.base_runner import BaseRunner
from lightx2v.models.runners.native_inference import validate_a100_config
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v_platform.base.global_var import AI_DEVICE


@RUNNER_REGISTER("hymotion")
class HYMotionRunner(BaseRunner):
    def get_output_extension(self, input_info):
        return ".npz"

    def init_modules(self):
        validate_a100_config(self.config)
        self.model = HYMotionModel(self.config, torch.device(AI_DEVICE))

    @torch.inference_mode()
    def run_pipeline(self, input_info):
        result = self.model.generate(input_info.prompt, input_info.seed, input_info.num_frames, self.config.get("infer_steps"), self.config.get("cfg_scale"))
        smpl = construct_smpl_data_dict(result["rot6d"][0].clone(), result["transl"][0].clone(), fps=self.model.weights.output_mesh_fps)
        arrays = {k: (v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)) for k, v in smpl.items()}
        arrays.update({k: v.detach().cpu().numpy() for k, v in result.items() if isinstance(v, torch.Tensor)})
        for key, value in arrays.items():
            if np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all():
                raise FloatingPointError(f"Non-finite HY-Motion output: {key}")
        output = input_info.save_result_path
        if output:
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            with open(output, "wb") as stream:
                np.savez_compressed(stream, **arrays)
            self.record_output("motion", output)
        return {"motion": result}
