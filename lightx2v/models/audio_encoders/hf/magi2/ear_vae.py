# SPDX-License-Identifier: Apache-2.0
"""44.1 kHz stereo codec for MAGI-2, based on εar-VAE (Eps-Acoustic-Revolution-Lab, Apache-2.0)."""

from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import remove_weight_norm, weight_norm

from lightx2v_platform.ops.magi2.attention import flash_attention

from .audio_vae import OobleckDecoder, OobleckResidualUnit, Snake1d, remap_stable_audio_decoder_state_dict

_STRIDES = (2, 4, 4, 4, 8)
_MULTIPLIERS = (1, 2, 4, 8, 16)


def _encoder():
    channels = 128
    layers = [weight_norm(nn.Conv1d(2, channels, 7, padding=3))]
    for mult, stride in zip(_MULTIPLIERS, _STRIDES):
        width = 128 * mult
        layers.append(
            nn.Sequential(
                *(OobleckResidualUnit(channels, dilation=d) for d in (1, 3, 9)),
                Snake1d(channels),
                weight_norm(nn.Conv1d(channels, width, 2 * stride, stride=stride, padding=stride // 2)),
            )
        )
        channels = width
    return nn.Sequential(*layers, Snake1d(channels), weight_norm(nn.Conv1d(channels, 128, 3, padding=1)))


def _weights(state):
    weights = remap_stable_audio_decoder_state_dict(state, num_blocks=len(_STRIDES))
    for name, value in state.items():
        if name.startswith("encoder."):
            parts = name.replace(".layers.", ".").split(".")
            if len(parts) == 5:
                parts[3] = ("snake1", "conv1", "snake2", "conv2")[int(parts[3])]
            if parts[-1] in ("alpha", "beta"):
                value = value.view(1, -1, 1)
            weights[".".join(parts)] = value
        elif name.startswith("transformers."):
            name = name.removeprefix("transformers.").replace("rotary_pos_emb.inv_freq", "inv_freq")
            name = name.replace("norm.gamma", "norm.weight").replace("norm.beta", "norm.bias")
            name = name.replace("self_attn.", "").replace("ff.ff.0.proj.", "up.").replace("ff.ff.2.", "down.")
            weights[name] = value
    return weights


class EarBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre_norm = nn.LayerNorm(64)
        self.to_qkv = nn.Linear(64, 192, bias=False)
        self.to_out = nn.Linear(64, 64, bias=False)
        self.ff_norm = nn.LayerNorm(64)
        self.up = nn.Linear(64, 512)
        self.down = nn.Linear(256, 64)

    def forward(self, x, cos, sin):
        def rotate(tensor):
            a, b = tensor.chunk(2, -1)
            return tensor * cos + torch.cat((-b, a), -1) * sin

        q, k, v = self.to_qkv(self.pre_norm(x)).view(x.size(1), 3, 2, 32).unbind(1)
        q, k, v = rotate(q).half(), rotate(k).half(), v.half()
        attn = flash_attention(q, k, v)
        if attn is None:
            q, k, v = (t.transpose(0, 1)[None] for t in (q, k, v))
            attn = F.scaled_dot_product_attention(q, k, v)[0].transpose(0, 1)
        x = x + self.to_out(attn.reshape_as(x).float())
        hidden, gate = self.up(self.ff_norm(x)).chunk(2, -1)
        return x + self.down(hidden * F.silu(gate))


class EarVAE(nn.Module):
    def __init__(self, path, stats_path):
        super().__init__()
        self.encoder = _encoder()
        self.decoder = OobleckDecoder(channels=128, input_channels=64, audio_channels=2, upsampling_ratios=list(reversed(_STRIDES)), channel_multiples=list(_MULTIPLIERS))
        self.layers = nn.ModuleList([EarBlock(), EarBlock()])
        self.register_buffer("inv_freq", torch.empty(16))
        state = torch.load(Path(path) / "pretrained_weight/ear_vae_44k.pyt", map_location="cpu", weights_only=True)
        self.load_state_dict(_weights(state))
        # Legacy weight_norm otherwise leaves an unregistered device tensor after offload.
        for layer in self.modules():
            if isinstance(layer, (nn.Conv1d, nn.ConvTranspose1d)):
                remove_weight_norm(layer)
        stats = load_file(stats_path)
        self.register_buffer("mean", stats["mean"].float())
        self.register_buffer("std", stats["std"].float())
        self.eval().requires_grad_(False)

    def encode(self, waveform):
        mean = self.encoder(waveform[None])[0, :64].T
        return (mean - self.mean) / self.std

    def decode(self, audio):
        x = (audio * self.std + self.mean)[None]
        angles = torch.outer(torch.arange(len(audio), dtype=torch.float32, device=x.device), self.inv_freq).repeat(1, 2)
        cos, sin = angles.cos()[:, None], angles.sin()[:, None]
        for layer in self.layers:
            x = layer(x, cos, sin)
        return self.decoder(x.transpose(1, 2))[0]
