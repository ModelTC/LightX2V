import zlib
from pathlib import Path

import numpy as np
import torch
from diffusers.image_processor import VaeImageProcessor

from lightx2v.models.networks.sdxl.model import SDXLModel
from lightx2v.models.runners.base_runner import BaseRunner
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v_platform.base.global_var import AI_DEVICE

from .inputs import validate_inputs
from .request_spec import OUTPUT_EXTENSIONS


@RUNNER_REGISTER("sdxl")
class SDXLRunner(BaseRunner):
    def init_modules(self):
        self.model = SDXLModel(self.config, torch.device(AI_DEVICE))

    def resolve_request_seed(self, request_data):
        if request_data.get("generator") is not None and request_data.get("seed") is not None:
            raise ValueError("Choose either seed or generator")
        return None if request_data.get("generator") is not None else request_data.get("seed", self.config["request_defaults"].get("seed"))

    def create_input_info(self, request_data):
        request = super().create_input_info(request_data)
        validate_inputs(request)
        return request

    def get_output_extension(self, input_info):
        return OUTPUT_EXTENSIONS[input_info.output_type]

    @torch.inference_mode()
    def run_pipeline(self, input_info):
        images = self.model.generate(input_info)
        key = "image" if len(images) == 1 else "images"
        kind = input_info.output_type
        output = Path(input_info.save_result_path) if input_info.save_result_path else None
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
        if kind == "pil":
            pictures = VaeImageProcessor.numpy_to_pil(VaeImageProcessor.pt_to_numpy(images))
            if output:
                for index, picture in enumerate(pictures):
                    path = output if len(pictures) == 1 else output.with_name(f"{output.stem}_{index:03d}{output.suffix}")
                    if self.model.unet_ops and path.suffix.lower() == ".png":
                        picture.save(path, compress_level=1, compress_type=zlib.Z_RLE)
                    else:
                        picture.save(path)
                    self.record_output("image", path)
            if not input_info.return_result_tensor:
                images = pictures[0] if len(pictures) == 1 else pictures
        else:
            if kind == "np":
                images = VaeImageProcessor.pt_to_numpy(images)
            if output:
                path = output.with_suffix(self.get_output_extension(input_info))
                if kind == "np":
                    np.save(path, images)
                else:
                    torch.save(images.cpu(), path)
                self.record_output(kind, path)
        return {key: images}
