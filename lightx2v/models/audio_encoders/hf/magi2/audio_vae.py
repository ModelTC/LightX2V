# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 Stable-Audio Oobleck decoder (25 fps latents -> 51200 Hz -> 44100 Hz stereo)."""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict

import torch
from safetensors import safe_open
from torch import nn
from torch.nn.utils import remove_weight_norm, weight_norm

from lightx2v_platform.base.global_var import AI_DEVICE

torch_device_module = getattr(torch, AI_DEVICE)

_CHECKPOINT_PREFIX = "pretransform.model."
_DECODER_BLOCK_NAMES = ("snake1", "conv_t1", "res_unit1", "res_unit2", "res_unit3")
_RESIDUAL_UNIT_NAMES = ("snake1", "conv1", "snake2", "conv2")


class Snake1d(nn.Module):
    def __init__(self, hidden_dim: int, logscale: bool = True) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(1, hidden_dim, 1))
        self.beta = nn.Parameter(torch.zeros(1, hidden_dim, 1))
        self.logscale = logscale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        alpha = torch.exp(self.alpha) if self.logscale else self.alpha
        beta = torch.exp(self.beta) if self.logscale else self.beta
        x = x.reshape(shape[0], shape[1], -1)
        x = x + (beta + 1e-9).reciprocal() * torch.sin(alpha * x).pow(2)
        return x.reshape(shape)


class OobleckResidualUnit(nn.Module):
    def __init__(self, dim: int, dilation: int = 1) -> None:
        super().__init__()
        pad = ((7 - 1) * dilation) // 2
        self.snake1 = Snake1d(dim)
        self.conv1 = weight_norm(nn.Conv1d(dim, dim, kernel_size=7, dilation=dilation, padding=pad))
        self.snake2 = Snake1d(dim)
        self.conv2 = weight_norm(nn.Conv1d(dim, dim, kernel_size=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv1(self.snake1(x))
        y = self.conv2(self.snake2(y))
        pad = (x.shape[-1] - y.shape[-1]) // 2
        if pad > 0:
            x = x[..., pad:-pad]
        return x + y


class OobleckDecoderBlock(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, stride: int, output_padding: int) -> None:
        super().__init__()
        self.snake1 = Snake1d(input_dim)
        self.conv_t1 = weight_norm(
            nn.ConvTranspose1d(
                input_dim,
                output_dim,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
                output_padding=output_padding,
            )
        )
        self.res_unit1 = OobleckResidualUnit(output_dim, dilation=1)
        self.res_unit2 = OobleckResidualUnit(output_dim, dilation=3)
        self.res_unit3 = OobleckResidualUnit(output_dim, dilation=9)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.snake1(x)
        x = self.conv_t1(x)
        x = self.res_unit1(x)
        x = self.res_unit2(x)
        return self.res_unit3(x)


class OobleckDecoder(nn.Module):
    def __init__(
        self,
        *,
        channels: int,
        input_channels: int,
        audio_channels: int,
        upsampling_ratios: list[int],
        channel_multiples: list[int],
    ) -> None:
        super().__init__()
        mults = [1] + list(channel_multiples)
        self.conv1 = weight_norm(nn.Conv1d(input_channels, channels * mults[-1], kernel_size=7, padding=3))
        self.block = nn.ModuleList(
            [
                OobleckDecoderBlock(
                    input_dim=channels * mults[len(upsampling_ratios) - i],
                    output_dim=channels * mults[len(upsampling_ratios) - i - 1],
                    stride=stride,
                    output_padding=stride % 2,
                )
                for i, stride in enumerate(upsampling_ratios)
            ]
        )
        self.snake1 = Snake1d(channels)
        self.conv2 = weight_norm(nn.Conv1d(channels, audio_channels, kernel_size=7, padding=3, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        for layer in self.block:
            x = layer(x)
        x = self.snake1(x)
        return self.conv2(x)


def _remap_decoder_key(key: str, *, num_blocks: int) -> str:
    head, index, tail = key.split(".", 2)
    assert head == "layers", f"Unexpected oobleck decoder key {key}"
    idx = int(index)
    if idx == 0:
        return f"conv1.{tail}"
    if idx == num_blocks + 1:
        return f"snake1.{tail}"
    if idx == num_blocks + 2:
        return f"conv2.{tail}"
    inner_head, inner_index, inner_tail = tail.split(".", 2)
    assert inner_head == "layers", f"Unexpected oobleck decoder key {key}"
    name = _DECODER_BLOCK_NAMES[int(inner_index)]
    if name.startswith("res_unit"):
        unit_head, unit_index, unit_tail = inner_tail.split(".", 2)
        assert unit_head == "layers", f"Unexpected oobleck decoder key {key}"
        inner_tail = f"{_RESIDUAL_UNIT_NAMES[int(unit_index)]}.{unit_tail}"
    return f"block.{idx - 1}.{name}.{inner_tail}"


def remap_stable_audio_decoder_state_dict(state_dict: dict[str, torch.Tensor], *, num_blocks: int) -> dict[str, torch.Tensor]:
    remapped: dict[str, torch.Tensor] = {}
    for key, tensor in state_dict.items():
        name = key.removeprefix(_CHECKPOINT_PREFIX)
        if not name.startswith("decoder.layers."):
            continue
        target = "decoder." + _remap_decoder_key(name.removeprefix("decoder."), num_blocks=num_blocks)
        if target.endswith(("alpha", "beta")):
            tensor = tensor.reshape(1, -1, 1)
        remapped[target] = tensor
    return remapped


def resample_fft(x: torch.Tensor, *, orig_freq: int, new_freq: int) -> torch.Tensor:
    """FFT-domain resampling matching scipy.signal.resample."""
    n_x = x.shape[-1]
    num = n_x * new_freq // orig_freq
    if num == n_x:
        return x
    spectrum = torch.fft.rfft(x, dim=-1)
    m = min(num, n_x)
    spectrum = spectrum[..., : m // 2 + 1].clone()
    if m % 2 == 0:
        spectrum[..., m // 2] *= 2.0 if num < n_x else 0.5
    return torch.fft.irfft(spectrum * (num / n_x), n=num, dim=-1)


class Magi2AudioVAE(nn.Module):
    """Stable-Audio Oobleck VAE decoder for MAGI-2 audio latents."""

    def __init__(
        self,
        *,
        latent_dim: int = 64,
        io_channels: int = 2,
        channels: int = 128,
        c_mults: tuple[int, ...] = (1, 2, 4, 8, 16),
        strides: tuple[int, ...] = (2, 4, 4, 8, 8),
        downsampling_ratio: int = 2048,
        native_sample_rate: int = 51200,
        output_sample_rate: int = 44100,
        final_tanh: bool = False,
        cpu_offload: bool = False,
    ) -> None:
        super().__init__()
        if math.prod(strides) != downsampling_ratio:
            raise ValueError(f"Audio VAE strides {strides} do not multiply to {downsampling_ratio}")
        self.latent_dim = latent_dim
        self.audio_channels = io_channels
        self.downsampling_ratio = downsampling_ratio
        self.native_sample_rate = native_sample_rate
        self.sample_rate = output_sample_rate
        self.final_tanh = final_tanh
        self.num_blocks = len(strides)
        self.cpu_offload = cpu_offload

        self.decoder = OobleckDecoder(
            channels=channels,
            input_channels=latent_dim,
            audio_channels=io_channels,
            upsampling_ratios=list(reversed(strides)),
            channel_multiples=list(c_mults),
        )

    def remove_weight_norms(self) -> None:
        for mod in self.decoder.modules():
            if hasattr(mod, "weight_g") and hasattr(mod, "weight_v"):
                remove_weight_norm(mod)

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Accept `(T, 64)` or `(B, 64, T)` latents; return `(2, N)` or `(B, 2, N)` float32 waveform."""
        is_packed_2d = latents.ndim == 2 and latents.shape[-1] == self.latent_dim
        if is_packed_2d:
            x = latents.t().unsqueeze(0)
        elif latents.ndim == 2:
            x = latents.unsqueeze(0)
        else:
            x = latents

        param = next(self.decoder.parameters())
        restore_cpu = False
        if self.cpu_offload and param.device.type == "cpu":
            self.to(torch_device_module.current_device())
            param = next(self.decoder.parameters())
            restore_cpu = True

        try:
            waveform = self.decoder(x.to(device=param.device, dtype=param.dtype))
            if self.final_tanh:
                waveform = torch.tanh(waveform)
            waveform = resample_fft(waveform.float(), orig_freq=self.native_sample_rate, new_freq=self.sample_rate)
            out = waveform.squeeze(0) if latents.ndim == 2 else waveform
            return out.cpu()
        finally:
            if restore_cpu:
                self.to("cpu")
                torch_device_module.empty_cache()


def load_magi2_audio_vae(
    *,
    component_path: str,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    cpu_offload: bool = False,
) -> Magi2AudioVAE:
    cfg_path = os.path.join(component_path, "model_config.json")
    kwargs: dict = {}
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            raw_cfg = json.load(f)
        model_cfg = raw_cfg.get("model", {})
        dec_cfg = model_cfg.get("pretransform", {}).get("config", {}).get("decoder", {}).get("config", {})
        if dec_cfg:
            kwargs["io_channels"] = int(dec_cfg.get("out_channels", 2))
            kwargs["channels"] = int(dec_cfg.get("channels", 128))
            kwargs["c_mults"] = tuple(int(v) for v in dec_cfg.get("c_mults", (1, 2, 4, 8, 16)))
            kwargs["strides"] = tuple(int(v) for v in dec_cfg.get("strides", (2, 4, 4, 8, 8)))
            kwargs["final_tanh"] = bool(dec_cfg.get("final_tanh", False))
            kwargs["latent_dim"] = int(dec_cfg.get("in_channels", 64))

    audio_vae = Magi2AudioVAE(cpu_offload=cpu_offload, **kwargs)
    index_path = os.path.join(component_path, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            weight_map = {k: os.path.join(component_path, v) for k, v in json.load(f)["weight_map"].items()}
    else:
        single = os.path.join(component_path, "model.safetensors")
        with safe_open(single, framework="pt") as handle:
            weight_map = {k: single for k in handle.keys()}

    by_file: dict[str, list[str]] = defaultdict(list)
    for k, p in weight_map.items():
        if k.removeprefix(_CHECKPOINT_PREFIX).startswith("decoder.layers."):
            by_file[p].append(k)

    raw_weights: dict[str, torch.Tensor] = {}
    for p, names in by_file.items():
        with safe_open(p, framework="pt") as handle:
            for k in names:
                raw_weights[k] = handle.get_tensor(k)

    state_dict = remap_stable_audio_decoder_state_dict(raw_weights, num_blocks=audio_vae.num_blocks)
    audio_vae.load_state_dict(state_dict, strict=True)
    audio_vae.remove_weight_norms()
    target_device = torch.device("cpu") if cpu_offload else device
    return audio_vae.to(device=target_device, dtype=dtype).eval()
