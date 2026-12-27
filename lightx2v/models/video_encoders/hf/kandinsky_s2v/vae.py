import os

import PIL.Image
import torch
from diffusers import AutoencoderKLHunyuanVideo
from diffusers.video_processor import VideoProcessor

from lightx2v_platform.base.global_var import AI_DEVICE


class KandinskyS2VVAE:
    """The HunyuanVideo VAE in BF16, with the Diffusers defaults: decodes run in temporal tiles of 16 frames.

    Latents are channels-last, ``(frames, height, width, channels)``. Under CPU offload the model visits the
    device for each call.
    """

    def __init__(self, model_path, device, cpu_offload=False):
        self.device = device
        self.cpu_offload = cpu_offload
        self.model = AutoencoderKLHunyuanVideo.from_pretrained(os.path.join(model_path, "vae"), torch_dtype=torch.bfloat16).eval()
        self.model.to(torch.device("cpu") if cpu_offload else device)
        self.scaling_factor = self.model.config.scaling_factor
        self.processor = VideoProcessor(vae_scale_factor=8)

    def _on_device(self):
        if self.cpu_offload:
            self.model.to(self.device)

    def _off_device(self):
        if self.cpu_offload:
            self.model.to("cpu")

    @torch.no_grad()
    def encode_image(self, image, height, width, generator):
        """Resize to cover ``(height, width)``, center-crop and encode to ``(1, H/8, W/8, C)``; the posterior is sampled with ``generator``."""
        # The rounding the model was trained with; the processor's own crop shifts some aspect ratios by a pixel.
        scale = max(width / image.width, height / image.height)
        resized = image.resize((round(image.width * scale), round(image.height * scale)), resample=PIL.Image.Resampling.BILINEAR)
        left, top = round((resized.width - width) / 2), round((resized.height - height) / 2)
        cropped = resized.crop((left, top, left + width, top + height))
        pixels = self.processor.preprocess(cropped, height=height, width=width).to(self.device, torch.bfloat16).unsqueeze(2)
        try:
            self._on_device()
            latent = self.model.encode(pixels).latent_dist.sample(generator)
        finally:
            self._off_device()
        return (latent.permute(0, 2, 3, 4, 1) * self.scaling_factor)[0]

    @torch.no_grad()
    def decode(self, latents):
        """``(T, H, W, C)`` latents -> ``(1, 3, 4T - 3, 8H, 8W)`` FP32 pixels in ``[-1, 1]``, decoded under BF16 autocast."""
        latents = (latents / self.scaling_factor).permute(3, 0, 1, 2).unsqueeze(0)
        try:
            self._on_device()
            with torch.autocast(AI_DEVICE, dtype=torch.bfloat16):
                pixels = self.model.decode(latents.to(torch.bfloat16)).sample
        finally:
            self._off_device()
        return pixels.float()
