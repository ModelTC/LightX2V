# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 base decoders. The original MAGI-2 repository must be on sys.path."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

if TYPE_CHECKING:
    from inference.common.magi2_config import Magi2Config


class _AudioSDPA(torch.nn.Module):
    """Retain the native εar-VAE QKV, rotary embedding and output projections."""

    def __init__(self, attn):
        super().__init__()
        self.to_qkv, self.to_out, self.heads = attn.to_qkv, attn.to_out, attn.num_heads

    def forward(self, x, rotary_pos_emb):
        from inference.model.ear_vae import apply_rotary_pos_emb

        b, n, _ = x.shape
        q, k, v = self.to_qkv(x).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        q = apply_rotary_pos_emb(q.float(), rotary_pos_emb)
        k = apply_rotary_pos_emb(k.float(), rotary_pos_emb)
        out = F.scaled_dot_product_attention(q.half(), k.half(), v.half())
        return self.to_out(out.transpose(1, 2).reshape(b, n, -1).to(x.dtype))


def _audio(latent, ec, device):
    from inference.model.ear_vae import EAR_VAE

    model = EAR_VAE()
    path = Path(ec.audio_vae_model_path) / "pretrained_weight" / "ear_vae_44k.pyt"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    del model.encoder
    # Fold the legacy weight_norm on the host before moving the convolutions to MLU.
    for module in model.decoder.modules():
        if hasattr(module, "weight_g"):
            torch.nn.utils.remove_weight_norm(module)
    for block in model.transformers.layers:
        block.self_attn = _AudioSDPA(block.self_attn)
    model.eval().requires_grad_(False).to(device)
    stats = load_file(ec.audio_latent_stats_path)
    mean, std = (stats[k].to(device, torch.float32).view(1, 64, 1) for k in ("mean", "std"))
    z = latent.T[None].to(device, torch.float32) * std + mean
    waveform = model.decode(z)[0].T.float().contiguous().cpu().numpy()
    if not np.isfinite(waveform).all():
        raise FloatingPointError("Non-finite MAGI-2 audio samples")
    return waveform


def _video(latent, ec, device):
    if ec.video_decoder == "turbo":
        from inference.model.turbo_vaed import get_turbo_vaed

        dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
        decoder = get_turbo_vaed(ec.turbo_vae_model_path, device, dtype)
    elif ec.video_decoder == "wan":
        from inference.model.vae2_2 import Wan2_2_VAE

        dtype = torch.float32
        decoder = Wan2_2_VAE(vae_pth=ec.vae_model_path, device=device, dtype=dtype)
    else:
        raise ValueError(f"Unknown MAGI-2 video decoder {ec.video_decoder!r}")
    # Native Wan2.2 decorates each block with torch.compile; skip backend-specific compilation here.
    with torch.compiler.set_stance("force_eager"):
        pixels = decoder.decode(latent[None].to(device, dtype))[0]
    frames = []
    for part in pixels.split(16, dim=1):
        if not torch.isfinite(part).all().item():
            raise FloatingPointError("Non-finite MAGI-2 video pixels")
        rgb = part.float().mul(0.5).add(0.5).clamp(0, 1).mul(255)
        frames.append(rgb.permute(1, 2, 3, 0).to(torch.uint8).cpu())
    # The reference pipeline repeats the last frame once to match the requested duration.
    return torch.cat([*frames, frames[-1][-1:]]).contiguous().numpy()


@torch.no_grad()
def decode(video: torch.Tensor, audio: torch.Tensor, config: Magi2Config, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Decode [48,T,H,W] and [A,64] to uint8 RGB [T',H',W',3] and 44.1 kHz stereo float32 [S,2]."""
    if video.ndim != 4 or video.shape[0] != 48 or audio.ndim != 2 or audio.shape[1] != 64:
        raise ValueError(f"Expected MAGI-2 [48,T,H,W] and [A,64] latents, got {video.shape} and {audio.shape}")
    ec = config.evaluation_config
    device = torch.device(device)
    return _video(video, ec, device), _audio(audio, ec, device)
