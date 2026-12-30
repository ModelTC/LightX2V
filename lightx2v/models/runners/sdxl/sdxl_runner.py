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
        if request_data.get("generator") is None:
            return request_data.get("seed", self.config["request_defaults"].get("seed"))
        if request_data.get("seed") is not None:
            raise ValueError("Choose either seed or generator")
        return None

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
        if kind == "pil" and (output or not input_info.return_result_tensor):
            pictures = VaeImageProcessor.numpy_to_pil(VaeImageProcessor.pt_to_numpy(images))
            if output:
                save_options = {}
                if output.suffix.lower() == ".png":
                    save_options = {"compress_level": 1, "compress_type": zlib.Z_RLE}
                for index, picture in enumerate(pictures):
                    path = output if len(pictures) == 1 else output.with_name(f"{output.stem}_{index:03d}{output.suffix}")
                    picture.save(path, **save_options)
            if not input_info.return_result_tensor:
                images = pictures[0] if len(pictures) == 1 else pictures
        elif kind == "np":
            images = VaeImageProcessor.pt_to_numpy(images)
            if output:
                np.save(output.with_suffix(self.get_output_extension(input_info)), images)
        elif output:
            torch.save(images.cpu(), output.with_suffix(self.get_output_extension(input_info)))
        return {key: images}
