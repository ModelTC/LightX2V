# SPDX-License-Identifier: Apache-2.0
"""Official MAGI-2 εar-VAE audio encoder/decoder (44.1 kHz stereo <-> 64-ch latents at 1/1024 rate)."""

from __future__ import annotations

import math
import os
from functools import reduce

import torch
import torch.nn.functional as F
from einops import rearrange
from loguru import logger
from safetensors.torch import load_file
from torch import nn
from torch.nn.utils import weight_norm

from lightx2v.models.networks.magi2.vae_quant import restore_vae_weights
from lightx2v_platform.base.global_var import AI_DEVICE
from lightx2v_platform.ops.magi2 import backend

try:
    from flash_attn import flash_attn_func as _flash_attn_func
except ImportError:
    _flash_attn_func = None

torch_device_module = getattr(torch, AI_DEVICE)


def _wn_conv1d(*args, **kwargs) -> nn.Module:
    return weight_norm(nn.Conv1d(*args, **kwargs))


def _wn_conv_transpose1d(*args, **kwargs) -> nn.Module:
    return weight_norm(nn.ConvTranspose1d(*args, **kwargs))


class SnakeBeta(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = torch.exp(self.alpha.unsqueeze(0).unsqueeze(-1))
        beta = torch.exp(self.beta.unsqueeze(0).unsqueeze(-1))
        return x + (1.0 / (beta + 1e-9)) * torch.pow(torch.sin(x * alpha), 2)


class EarResidualUnit(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        act = SnakeBeta(channels)
        padding = (dilation * (7 - 1)) // 2
        self.layers = nn.Sequential(
            act,
            _wn_conv1d(channels, channels, kernel_size=7, dilation=dilation, padding=padding),
            act,
            _wn_conv1d(channels, channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.layers(x)


class EarEncoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            EarResidualUnit(in_channels, dilation=1),
            EarResidualUnit(in_channels, dilation=3),
            EarResidualUnit(in_channels, dilation=9),
            SnakeBeta(in_channels),
            _wn_conv1d(in_channels, out_channels, kernel_size=2 * stride, stride=stride, padding=math.ceil(stride / 2)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class EarDecoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            SnakeBeta(in_channels),
            _wn_conv_transpose1d(in_channels, out_channels, kernel_size=2 * stride, stride=stride, padding=math.ceil(stride / 2)),
            EarResidualUnit(out_channels, dilation=1),
            EarResidualUnit(out_channels, dilation=3),
            EarResidualUnit(out_channels, dilation=9),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class EarOobleckEncoder(nn.Module):
    def __init__(self, in_channels: int, channels: int, latent_dim: int, c_mults: list[int], strides: list[int]) -> None:
        super().__init__()
        widths = [channels * m for m in [1] + c_mults]
        layers: list[nn.Module] = [_wn_conv1d(in_channels, widths[0], kernel_size=7, padding=3)]
        layers += [EarEncoderBlock(widths[i], widths[i + 1], strides[i]) for i in range(len(strides))]
        layers += [SnakeBeta(widths[-1]), _wn_conv1d(widths[-1], latent_dim, kernel_size=3, padding=1)]
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class EarOobleckDecoder(nn.Module):
    def __init__(self, out_channels: int, channels: int, latent_dim: int, c_mults: list[int], strides: list[int]) -> None:
        super().__init__()
        widths = [channels * m for m in [1] + c_mults]
        layers: list[nn.Module] = [_wn_conv1d(latent_dim, widths[-1], kernel_size=7, padding=3)]
        layers += [EarDecoderBlock(widths[i], widths[i - 1], strides[i - 1]) for i in range(len(strides), 0, -1)]
        layers += [SnakeBeta(widths[0]), _wn_conv1d(widths[0], out_channels, kernel_size=7, padding=3, bias=False)]
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class EarRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    @torch.amp.autocast("cuda", enabled=False)
    def forward_from_seq_len(self, seq_len: int) -> torch.Tensor:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.einsum("i , j -> i j", t, self.inv_freq)
        return torch.cat((freqs, freqs), dim=-1)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x = rearrange(x, "... (j d) -> ... j d", j=2)
    x1, x2 = x.unbind(dim=-2)
    return torch.cat((-x2, x1), dim=-1)


@torch.amp.autocast("cuda", enabled=False)
def _apply_rotary_pos_emb(t: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    out_dtype = t.dtype
    dtype = reduce(torch.promote_types, (t.dtype, freqs.dtype, torch.float32))
    rot_dim, seq_len = freqs.shape[-1], t.shape[-2]
    freqs, t = freqs.to(dtype), t.to(dtype)
    freqs = freqs[-seq_len:, :]
    t_rot, t_unrot = t[..., :rot_dim], t[..., rot_dim:]
    t_rot = (t_rot * freqs.cos()) + (_rotate_half(t_rot) * freqs.sin())
    return torch.cat((t_rot.to(out_dtype), t_unrot.to(out_dtype)), dim=-1)


class EarLayerNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.register_buffer("beta", torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, x.shape[-1:], weight=self.gamma, bias=self.beta)


class EarGLU(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, activation: nn.Module) -> None:
        super().__init__()
        self.act = activation
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, gate = self.proj(x).chunk(2, dim=-1)
        return x * self.act(gate)


class EarFeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4) -> None:
        super().__init__()
        inner_dim = int(dim * mult)
        self.ff = nn.Sequential(EarGLU(dim, inner_dim, nn.SiLU()), nn.Identity(), nn.Linear(inner_dim, dim), nn.Identity())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ff(x)


class EarAttention(nn.Module):
    def __init__(self, dim: int, dim_heads: int) -> None:
        super().__init__()
        self.num_heads = dim // dim_heads
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, rotary_pos_emb: torch.Tensor) -> torch.Tensor:
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.num_heads) for t in (q, k, v))
        dtype = q.dtype
        freqs = rotary_pos_emb.to(torch.float32)
        q = _apply_rotary_pos_emb(q.to(torch.float32), freqs).to(dtype)
        k = _apply_rotary_pos_emb(k.to(torch.float32), freqs).to(dtype)

        if _flash_attn_func is not None and x.is_cuda:
            qf, kf, vf = (rearrange(t, "b h n d -> b n h d").to(torch.float16) for t in (q, k, v))
            out = _flash_attn_func(qf, kf, vf).to(dtype=x.dtype)
            out = rearrange(out, "b n h d -> b n (h d)")
        else:
            out = F.scaled_dot_product_attention(q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)).to(dtype=x.dtype)
            out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class EarTransformerBlock(nn.Module):
    def __init__(self, dim: int, dim_heads: int) -> None:
        super().__init__()
        self.pre_norm = EarLayerNorm(dim)
        self.self_attn = EarAttention(dim, dim_heads)
        self.ff_norm = EarLayerNorm(dim)
        self.ff = EarFeedForward(dim)

    def forward(self, x: torch.Tensor, rotary_pos_emb: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.pre_norm(x), rotary_pos_emb)
        return x + self.ff(self.ff_norm(x))


class EarContinuousTransformer(nn.Module):
    def __init__(self, dim: int, depth: int, dim_heads: int) -> None:
        super().__init__()
        self.rotary_pos_emb = EarRotaryEmbedding(max(dim_heads // 2, 32))
        self.layers = nn.ModuleList([EarTransformerBlock(dim, dim_heads) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rotary_pos_emb = self.rotary_pos_emb.forward_from_seq_len(x.shape[1])
        for layer in self.layers:
            x = layer(x, rotary_pos_emb)
        return x


class EAR_VAE(nn.Module):
    """44.1 kHz εar-VAE (`strides=(2, 4, 4, 4, 8)`, total ratio 1024)."""

    def __init__(
        self,
        channels: int = 128,
        latent_dim: int = 64,
        c_mults: tuple[int, ...] = (1, 2, 4, 8, 16),
        strides: tuple[int, ...] = (2, 4, 4, 4, 8),
    ) -> None:
        super().__init__()
        c_list, s_list = list(c_mults), list(strides)
        self.encoder = EarOobleckEncoder(2, channels, 2 * latent_dim, c_list, s_list)
        self.transformers = EarContinuousTransformer(latent_dim, depth=2, dim_heads=32)
        self.decoder = EarOobleckDecoder(2, channels, latent_dim, c_list, s_list)

    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        mean, _ = self.encoder(audio).chunk(2, dim=1)
        return mean

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        z = self.transformers(z.permute(0, 2, 1)).permute(0, 2, 1)
        return self.decoder(z)


def _resolve_ear_vae_weights(model_dir: str) -> str:
    if os.path.isfile(model_dir):
        return model_dir
    for rel in (os.path.join("pretrained_weight", "ear_vae_44k.pyt"), "ear_vae_44k.pyt"):
        candidate = os.path.join(model_dir, rel)
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(f"Could not find ear_vae_44k.pyt under {model_dir}")


def _prepare_fp8_linears(model: EAR_VAE, state: dict[str, torch.Tensor]) -> None:
    from lightx2v.models.input_encoders.hf.q_linear import QuantLinearFp8

    class EarFp8Linear(QuantLinearFp8):
        # Keep the audio model in FP32 around BF16 projections with FP8 inputs.
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return super().forward(x.to(torch.bfloat16)).to(x.dtype)

    count = 0
    for name, layer in list(model.named_modules()):
        if isinstance(layer, nn.Linear) and state[name + ".weight"].dtype == torch.float8_e4m3fn:
            model.set_submodule(name, EarFp8Linear(layer.in_features, layer.out_features, bias=layer.bias is not None, dtype=torch.bfloat16))
            count += 1
    logger.info(f"[magi2] enabled FP8 on {count} εar-VAE transformer projections")


class Magi2EarVAE:
    """εar-VAE wrapper with latent mean/std normalization and optional CPU offload."""

    sample_rate: int = 44100
    downsampling_ratio: int = 1024

    def __init__(
        self,
        *,
        model_dir: str,
        stats_path: str,
        device: torch.device,
        cpu_offload: bool = False,
    ) -> None:
        if getattr(backend, "cpu_audio_vae", False):
            # Run the codec on CPU when the accelerator lacks dilated Conv1d.
            device = torch.device("cpu")
            cpu_offload = False
        self.device = device
        self.cpu_offload = cpu_offload
        self.vae = EAR_VAE()

        weights_path = _resolve_ear_vae_weights(model_dir)
        state = torch.load(weights_path, map_location="cpu", weights_only=False)
        use_fp8_linears = torch.device(device).type == "cuda" and any(weight.ndim == 2 and weight.dtype == torch.float8_e4m3fn for weight in state.values())
        restore_vae_weights(state, keep_fp8_linears=use_fp8_linears)
        if use_fp8_linears:
            _prepare_fp8_linears(self.vae, state)
        self.vae.load_state_dict(state, strict=True)
        del state

        target_device = torch.device("cpu") if cpu_offload else device
        self.vae.to(target_device).eval().requires_grad_(False)

        stats = load_file(stats_path)
        self.mean = stats["mean"].float().to(target_device).view(1, -1, 1)
        self.std = stats["std"].float().to(target_device).view(1, -1, 1)
        logger.info(f"[magi2] loaded εar-VAE from {weights_path} (cpu_offload={cpu_offload})")

    def _move(self, target: torch.device) -> None:
        self.vae.to(target)
        self.mean = self.mean.to(target)
        self.std = self.std.to(target)

    @torch.no_grad()
    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """`[2, S]` float32 stereo 44.1 kHz waveform -> `[S // 1024, 64]` normalized latents on CPU."""
        if self.cpu_offload:
            self._move(self.device)
        try:
            latents = self.vae.encode(waveform[None].float().to(self.device))
            return ((latents - self.mean) / self.std)[0].T.contiguous().cpu()
        finally:
            if self.cpu_offload:
                self._move(torch.device("cpu"))
                torch_device_module.empty_cache()

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """`[A, 64]` normalized latents -> `[2, A * 1024]` float32 stereo 44.1 kHz waveform on CPU."""
        if self.cpu_offload:
            self._move(self.device)
        try:
            z = latents.T[None].float().to(self.device) * self.std + self.mean
            return self.vae.decode(z)[0].float().cpu()
        finally:
            if self.cpu_offload:
                self._move(torch.device("cpu"))
                torch_device_module.empty_cache()


def load_magi2_ear_vae(
    *,
    model_dir: str,
    stats_path: str,
    device: torch.device,
    cpu_offload: bool = False,
) -> Magi2EarVAE:
    return Magi2EarVAE(model_dir=model_dir, stats_path=stats_path, device=device, cpu_offload=cpu_offload)
