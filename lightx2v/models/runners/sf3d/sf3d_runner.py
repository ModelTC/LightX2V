from pathlib import Path

import torch
from PIL import Image

from lightx2v.models.networks.sf3d.infer.image import remove_background, resize_foreground
from lightx2v.models.networks.sf3d.model import SF3DModel
from lightx2v.models.runners.base_runner import BaseRunner
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v_platform.base.global_var import AI_DEVICE, PLATFORM
from lightx2v_platform.ops.sf3d import MLU_FAST, create_background_session


@RUNNER_REGISTER("sf3d")
class SF3DRunner(BaseRunner):
    def get_output_extension(self, input_info):
        return ".glb"

    def init_modules(self):
        self.device = torch.device(AI_DEVICE)
        self.model = SF3DModel(self.config, self.device)
        self.background = create_background_session(self.device)
        if MLU_FAST and self.device.type == "mlu":
            from lightx2v_platform.ops.sf3d_fast import SF3DAcceleration

            self.fast = SF3DAcceleration(self.model.weights, self.background.inner_session)

        elif PLATFORM == "metax_cuda":
            from lightx2v_platform.ops import sf3d_metax

            if sf3d_metax.available(self.device, self.config):
                self.model.weights.metax_bake = sf3d_metax.bake

    def close(self):
        self.fast = None
        self.background = None
        super().close()

    @torch.inference_mode()
    def run_pipeline(self, input_info):
        if not input_info.image_path:
            raise ValueError("Provide an input image via --image_path or INPUT_PATH")
        output = input_info.save_result_path
        if output and Path(output).suffix.lower() != ".glb":
            raise ValueError("SF3D output must end in .glb to preserve PBR textures")
        with Image.open(input_info.image_path) as source:
            image = source.convert("RGBA")
        image = resize_foreground(remove_background(image, self.background), self.config["foreground_ratio"])
        # Keep scatter reductions reproducible without changing subsequent requests.
        previous = torch.get_deterministic_debug_mode()
        try:
            torch.use_deterministic_algorithms(self.config["deterministic_algorithms"])
            with torch.autocast(self.device.type, dtype=torch.bfloat16):
                mesh, _ = self.model.generate(image, self.config["bake_resolution"])
        finally:
            torch.set_deterministic_debug_mode(previous)
        if output:
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            mesh.export(output)
            self.record_output("mesh", output)
        return {"mesh": mesh}
