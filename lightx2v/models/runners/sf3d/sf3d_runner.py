from pathlib import Path

import rembg
import torch
from PIL import Image

from lightx2v.models.networks.sf3d.infer.image import remove_background, resize_foreground
from lightx2v.models.networks.sf3d.model import SF3DModel
from lightx2v.models.runners.base_runner import BaseRunner
from lightx2v.utils.envs import GET_DTYPE
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v_platform.base.global_var import AI_DEVICE, PLATFORM


@RUNNER_REGISTER("sf3d")
class SF3DRunner(BaseRunner):
    def get_output_extension(self, input_info):
        return ".glb"

    def init_modules(self):
        if PLATFORM not in ("cuda", "cambricon_mlu", "metax_cuda", "ascend_npu"):
            raise NotImplementedError(f"SF3D does not support PLATFORM={PLATFORM!r}")
        backend = getattr(torch, AI_DEVICE)
        if not backend.is_available():
            raise RuntimeError(f"SF3D requires an available {AI_DEVICE} device")
        if self.config.get("inference_dtype", "bf16") != "bf16" or GET_DTYPE() != torch.bfloat16:
            raise ValueError("These mixed-precision adapters require inference_dtype=bf16 and DTYPE=BF16")
        # Some torch_mlu versions do not expose a BF16 capability query.
        supports_bf16 = getattr(backend, "is_bf16_supported", None)
        bf16_available = supports_bf16() if supports_bf16 is not None else PLATFORM == "cambricon_mlu"
        if not bf16_available:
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
        if self.config.get("deterministic_algorithms", True):
            # UV normals/tangents use scatter reductions. A fixed seed alone
            # does not make their CUDA accumulation order deterministic.
            torch.use_deterministic_algorithms(True)
        self.model = SF3DModel(self.config, self.device)
        self.background = rembg.new_session(providers=["CPUExecutionProvider"])

    @torch.inference_mode()
    def run_pipeline(self, input_info):
        with Image.open(input_info.image_path) as source:
            image = source.convert("RGBA")
        image = resize_foreground(remove_background(image, self.background), self.config.get("foreground_ratio", 0.85))
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            mesh, _ = self.model.generate(image, self.config.get("bake_resolution", 1024))
        output = input_info.save_result_path
        if output:
            if Path(output).suffix.lower() != ".glb":
                raise ValueError("SF3D output must end in .glb to preserve PBR textures")
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            mesh.export(output)
            self.record_output("mesh", output)
        return {"mesh": mesh}
