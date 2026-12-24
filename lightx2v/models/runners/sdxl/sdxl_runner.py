from pathlib import Path

import numpy as np
import torch
from PIL import Image

from lightx2v.models.networks.sdxl.model import SDXLModel
from lightx2v.models.runners.base_runner import BaseRunner
from lightx2v.utils.envs import GET_DTYPE
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v_platform.base.global_var import AI_DEVICE, PLATFORM


@RUNNER_REGISTER("sdxl")
class SDXLRunner(BaseRunner):
    def init_modules(self):
        if PLATFORM not in ("cuda", "cambricon_mlu", "metax_cuda", "ascend_npu"):
            raise NotImplementedError(f"SDXL does not support PLATFORM={PLATFORM!r}")
        backend = getattr(torch, AI_DEVICE)
        if not backend.is_available():
            raise RuntimeError(f"SDXL requires an available {AI_DEVICE} device")
        if self.config.get("inference_dtype", "bf16") != "bf16" or GET_DTYPE() != torch.bfloat16:
            raise ValueError("These mixed-precision adapters require inference_dtype=bf16 and DTYPE=BF16")
        # Some torch_mlu versions do not expose a BF16 capability query.
        supports_bf16 = getattr(backend, "is_bf16_supported", None)
        bf16_available = supports_bf16() if supports_bf16 is not None else PLATFORM == "cambricon_mlu"
        if not bf16_available:
            raise NotImplementedError("This inference implementation requires native BF16 support")
        for key in ("parallel", "cpu_offload", "cpu_offload_numa", "seq_parallel", "cfg_parallel", "use_cuda_graph", "enable_compile", "use_compile", "dit_quantized", "enable_reuse"):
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

    def resolve_request_seed(self, request_data):
        if request_data.get("generator") is not None:
            if request_data.get("seed") is not None:
                raise ValueError("Choose either seed or generator")
            return None
        return request_data.get("seed", self.config.get("request_defaults", {}).get("seed"))

    def create_input_info(self, request_data):
        request = super().create_input_info(request_data)
        if len(request.size) != 2 or any(d <= 0 or d % 8 for d in request.size):
            raise ValueError("SDXL height and width must be positive multiples of 8")
        for name in ("original_size", "target_size", "crops_coords_top_left", "negative_original_size", "negative_target_size", "negative_crops_coords_top_left"):
            value = getattr(request, name)
            if value is not None and len(value) != 2:
                raise ValueError(f"{name} requires two values")
        if request.prompt is None and request.prompt_embeds is None:
            raise ValueError("Provide prompt or prompt_embeds")
        for prefix in ("", "negative_"):
            embeddings = getattr(request, prefix + "prompt_embeds")
            pooled = getattr(request, prefix + "pooled_prompt_embeds")
            if (embeddings is None) != (pooled is None):
                raise ValueError(f"Provide {prefix}prompt_embeds with {prefix}pooled_prompt_embeds")
            if embeddings is not None and (getattr(request, prefix + "prompt") is not None or getattr(request, prefix + "prompt_2") is not None):
                raise ValueError(f"Choose text or embeddings for {prefix}prompt")
        if request.num_images_per_prompt < 1:
            raise ValueError("num_images_per_prompt must be positive")
        if request.output_type not in self._extensions:
            raise ValueError(f"Unknown output type {request.output_type}")
        return request

    _extensions = {"pil": ".png", "np": ".npy", "pt": ".pt", "latent": ".pt"}

    def get_output_extension(self, input_info):
        return self._extensions[input_info.output_type]

    @torch.inference_mode()
    def run_pipeline(self, input_info):
        images = self.model.generate(input_info)
        kind = input_info.output_type
        output = Path(input_info.save_result_path) if input_info.save_result_path else None
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
        if kind == "pil":
            pixels = (images.permute(0, 2, 3, 1).float().cpu().numpy() * 255).round().astype(np.uint8)
            pictures = [Image.fromarray(frame) for frame in pixels]
            if output:
                for index, picture in enumerate(pictures):
                    path = output if len(pictures) == 1 else output.with_name(f"{output.stem}_{index:03d}{output.suffix}")
                    picture.save(path)
                    self.record_output("image", path)
            if not input_info.return_result_tensor:
                images = pictures
        else:
            if kind == "np":
                images = images.permute(0, 2, 3, 1).float().cpu().numpy()
            if output:
                path = output.with_suffix(self.get_output_extension(input_info))
                if kind == "np":
                    np.save(path, images)
                else:
                    torch.save(images.cpu(), path)
                self.record_output(kind, path)
        if isinstance(images, list) and len(images) == 1:
            return {"image": images[0]}
        return {"image": images} if len(images) == 1 else {"images": images}
