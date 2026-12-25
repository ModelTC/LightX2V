from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from loguru import logger

from lightx2v.models.input_encoders.hf.ideogram.text_encoder import IdeogramTextEncoder
from lightx2v.models.networks.ideogram.image_utils import check_size, reference_sizes, snapback
from lightx2v.models.networks.ideogram.model import IdeogramModel
from lightx2v.models.runners.default_runner import DefaultRunner
from lightx2v.models.schedulers.ideogram.scheduler import IdeogramScheduler
from lightx2v.models.video_encoders.hf.ideogram.vae import IdeogramVAE
from lightx2v.utils.image_io import load_rgb_image, save_image
from lightx2v.utils.input_info import ImageState
from lightx2v.utils.profiler import ProfilingContext4DebugL1
from lightx2v.utils.registry_factory import RUNNER_REGISTER
from lightx2v.utils.request_defaults import get_input_value
from lightx2v.utils.utils import is_main_process
from lightx2v_platform.base.global_var import AI_DEVICE


@RUNNER_REGISTER("ideogram")
class IdeogramRunner(DefaultRunner):
    input_info_state = ImageState

    def __init__(self, config):
        if config.get("enable_cfg", False) or config.get("sample_guide_scale", 1.0) != 1:
            raise ValueError("Ideogram 4.6 dev uses a single guidance-free prediction")
        for option in ("lazy_load", "unload_modules", "tensor_parallel", "pipefusion_parallel", "dit_quantized", "lora_configs", "cpu_offload_block_contiguous", "disagg_mode"):
            if config.get(option, False):
                raise ValueError(f"Ideogram 4.6 dev does not support {option}")
        if config.get("feature_caching", "NoCaching") != "NoCaching":
            raise ValueError("Ideogram 4.6 requires feature_caching='NoCaching'")
        if config.get("cpu_offload", False) and config.get("offload_granularity", "block") != "block":
            raise ValueError("Ideogram 4.6 supports block offload only")
        if config.get("seq_parallel", False) and config["num_attention_heads"] % config["parallel"]["seq_p_size"]:
            raise ValueError("seq_p_size must divide the number of attention heads")
        if config["infer_steps"] < 1 or config["std"] <= 0:
            raise ValueError("infer_steps and std must be positive")
        super().__init__(config)

    def init_scheduler(self):
        self.scheduler = IdeogramScheduler(self.config)

    def load_model(self):
        self.model = IdeogramModel(str(Path(self.config["model_path"]) / "transformer"), self.config, self.init_device)
        self.text_encoders = [IdeogramTextEncoder(self.config)]
        self.vae = IdeogramVAE(self.config)
        self.get_video_segment_num()

    def close(self):
        super().close()
        if self.scheduler.transformer_infer is not None:
            self.scheduler.transformer_infer.compiled_blocks.clear()
            self.scheduler.transformer_infer = None
        self.model = self.text_encoders = self.vae = None

    def create_input_info(self, request_data):
        info = super().create_input_info(request_data)
        if not info.prompt or not info.prompt.strip():
            raise ValueError("Ideogram 4.6 requires a prompt")
        if info.task == "i2i" and not info.image_path:
            raise ValueError("i2i requires one or more reference images in image_path")
        if info.task == "t2i" or info.size:
            if not info.size or len(info.size) != 2:
                raise ValueError("Specify size as [height, width]")
            check_size(*reversed(info.size))
        return info

    @torch.inference_mode()
    @ProfilingContext4DebugL1("Warmup")
    def run_warmup(self):
        size = get_input_value(self.config, "size", None)
        examples = [("t2i", "A cat in the mountains."), ("i2i", "Add a red hat to the cat. Keep the background unchanged.")]
        if self.model.seq_p_group is not None:
            # An odd token count also exercises Ulysses attention with padding.
            examples.append(("t2i", "A white cat in the mountains."))
        with torch.random.fork_rng(devices=[getattr(torch, AI_DEVICE).current_device()], device_type=AI_DEVICE):
            for task, prompt in examples:
                request = {"task": task, "prompt": prompt, "seed": 0}
                if task == "i2i":
                    request["image_path"] = [Image.new("RGB", (832, 1104))]
                elif size is None:
                    request["size"] = [1024, 1024]
                logger.info(f"Warming up Ideogram 4.6 {task}")
                self._generate(self.create_input_info(request), warmup=True)

    def _generate(self, info, warmup=False):
        self.input_info = info
        try:
            self.check_stop()
            images = [load_rgb_image(path) for path in info.image_path] if info.task == "i2i" else []
            sizes = reference_sizes(images)
            width, height = reversed(info.size) if info.size else sizes[0]
            with ProfilingContext4DebugL1("Run encoders"):
                text = self.text_encoders[0].infer(info.prompt, info.task)
                references = [self.vae.encode(image, size) for image, size in zip(images, sizes)]
                self.inputs = self.model.prepare_inputs(text, references, (height // 16, width // 16))
            self.scheduler.prepare(info.seed, height, width)
            if warmup:
                self.scheduler.step_pre(0)
                self.model.infer(self.inputs)
                self.scheduler.step_post()
            else:
                self.run_segment()
            with ProfilingContext4DebugL1("Run VAE Decoder"):
                image = self.vae.decode(self.scheduler.latents, height, width)
            if images:
                if not info.size and image.size != images[0].size:
                    image = image.resize(images[0].size, Image.Resampling.BICUBIC)
                if info.snapback and image.size == images[0].size:
                    image = snapback(image, images[0])
            return image
        finally:
            self.end_run()

    @torch.inference_mode()
    @ProfilingContext4DebugL1("RUN pipeline")
    def run_pipeline(self, input_info):
        image = self._generate(input_info)
        method = self.config.get("save_image_method", "opencv")
        if input_info.return_result_tensor or method == "opencv":
            image = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        if input_info.return_result_tensor:
            return {"images": [image]}
        if input_info.save_result_path and is_main_process():
            save_image(image, input_info.save_result_path, method)
            logger.info(f"Saved image to {input_info.save_result_path}")
        return {"images": None}
