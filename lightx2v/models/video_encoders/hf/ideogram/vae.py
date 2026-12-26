from pathlib import Path

import numpy as np
import torch
from PIL import Image
from diffusers import AutoencoderKLFlux2
from einops import rearrange

from lightx2v.utils.envs import GET_DTYPE, GET_SENSITIVE_DTYPE
from lightx2v_platform.base.global_var import AI_DEVICE


class IdeogramVAE:
    def __init__(self, config):
        self.dtype = GET_DTYPE()
        self.sensitive_dtype = GET_SENSITIVE_DTYPE()
        vae = AutoencoderKLFlux2.from_pretrained(Path(config["model_path"]) / "vae", torch_dtype=torch.float32)
        # The BN statistics are packed in (row, column, channel) order for each 2x2 patch.
        self.shift = vae.bn.running_mean.to(AI_DEVICE, self.sensitive_dtype)
        self.scale = (vae.bn.running_var + vae.config.batch_norm_eps).sqrt().to(AI_DEVICE, self.sensitive_dtype)
        self.vae = vae.to(AI_DEVICE, self.dtype).eval()

    def encode(self, image, size):
        if image.size != size:
            image = image.resize(size, Image.Resampling.BICUBIC)
        pixels = torch.from_numpy(np.array(image)).to(AI_DEVICE, torch.float32).permute(2, 0, 1)[None]
        z = self.vae.encode((pixels / 127.5 - 1).to(self.dtype)).latent_dist.mode().to(self.sensitive_dtype)
        z = rearrange(z, "1 c (h p) (w q) -> h w (p q c)", p=2, q=2)
        z = (z - self.shift) / self.scale
        return rearrange(z, "(h a) (w b) (p q c) -> h w (a p b q c)", a=2, b=2, p=2, q=2).to(self.dtype)

    def decode(self, latents, height, width):
        z = latents.to(self.sensitive_dtype) * self.scale + self.shift
        z = rearrange(z, "(h w) (p q c) -> 1 c (h p) (w q)", h=height // 16, w=width // 16, p=2, q=2)
        decoded = self.vae.decode(z.contiguous().to(self.dtype)).sample[0]
        pixels = ((decoded.float().clamp(-1, 1) + 1) * 127.5).round().byte()
        return Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy())
