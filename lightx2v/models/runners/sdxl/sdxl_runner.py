import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from lightx2v.models.networks.sdxl.model import SDXLModel
from lightx2v.models.runners.base_runner import BaseRunner
from lightx2v.utils.envs import GET_DTYPE
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v_platform.base.global_var import AI_DEVICE


@RUNNER_REGISTER("sdxl")
class SDXLRunner(BaseRunner):
    def init_modules(self):
        if os.getenv("PLATFORM", "cuda") != "cuda" or not torch.cuda.is_available():
            raise NotImplementedError("This implementation supports NVIDIA A100 CUDA inference only")
        if self.config.get("inference_dtype", "bf16") != "bf16" or GET_DTYPE() != torch.bfloat16:
            raise ValueError("These mixed-precision adapters require inference_dtype=bf16 and DTYPE=BF16")
        if not torch.cuda.is_bf16_supported():
            raise NotImplementedError("This inference implementation requires native BF16 support")
        for key in ("parallel", "cpu_offload", "cpu_offload_numa", "seq_parallel", "cfg_parallel", "use_cuda_graph", "enable_compile", "dit_quantized", "enable_reuse"):
            if self.config.get(key):
                raise NotImplementedError(f"{key} is not implemented in these single-card adapters")
        if self.config.get("feature_caching", "NoCaching") != "NoCaching":
            raise NotImplementedError("Feature caching is not implemented")
        if self.config.get("dit_quant_scheme", "Default") != "Default":
            raise NotImplementedError("Only unquantized checkpoints are supported")
        for key, backend in {"attn_type": "torch_sdpa", "ln_norm_type": "torch", "conv_type": "Default"}.items():
            if self.config.get(key, backend) != backend:
                raise NotImplementedError(f"{key}={self.config[key]!r} has not been implemented or validated")
        if "infer_steps" in self.config and (not isinstance(self.config["infer_steps"], int) or self.config["infer_steps"] < 1):
            raise ValueError("infer_steps must be a positive integer")
        self.device = torch.device(AI_DEVICE)
        self.model = SDXLModel(self.config, self.device)

    @torch.inference_mode()
    def run_pipeline(self, input_info):
        size = input_info.size
        image = self.model.generate(input_info.prompt, input_info.negative_prompt, input_info.seed, size, self.config.get("infer_steps", 30), self.config.get("cfg_scale", 5.0))
        pixels = (image[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)
        output = input_info.save_result_path
        if output:
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pixels).save(output)
        return {"image": image if input_info.return_result_tensor else Image.fromarray(pixels)}
