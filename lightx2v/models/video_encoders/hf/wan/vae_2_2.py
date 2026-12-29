# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import logging
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from lightx2v.common.checkpoint.weights import load_weights
from lightx2v.models.video_encoders.hf.wan.checkpoint import convert_to_channels_last_3d, use_channels_last_3d
from lightx2v.models.video_encoders.hf.wan.triton_norm import try_fused_wan_rmsnorm
from lightx2v_platform.base.global_var import AI_DEVICE

torch_device_module = getattr(torch, AI_DEVICE)

__all__ = [
    "Wan2_2_VAE",
]

CACHE_T = 2


def _extract_checkpoint_state_dict(raw):
    state = raw
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if isinstance(state, dict) and "gen_model" in state:
        state = state["gen_model"]
    if isinstance(state, dict) and "generator" in state:
        state = state["generator"]
    if not isinstance(state, dict):
        raise ValueError("Unsupported checkpoint format: expected a dict-like state_dict.")
    return state


def _map_lightvae_key_to_wanvae(key):
    def _map_resnet_tail(tail):
        if tail.startswith("norm1."):
            return "residual.0." + tail[len("norm1.") :]
        if tail.startswith("conv1."):
            return "residual.2." + tail[len("conv1.") :]
        if tail.startswith("norm2."):
            return "residual.3." + tail[len("norm2.") :]
        if tail.startswith("conv2."):
            return "residual.6." + tail[len("conv2.") :]
        if tail.startswith("conv_shortcut."):
            return "shortcut." + tail[len("conv_shortcut.") :]
        return tail

    if key.startswith("dynamic_feature_projection_heads."):
        return None

    if key.startswith("quant_conv."):
        return key.replace("quant_conv.", "conv1.", 1)
    if key.startswith("post_quant_conv."):
        return key.replace("post_quant_conv.", "conv2.", 1)

    if key.startswith("encoder.conv_in."):
        return key.replace("encoder.conv_in.", "encoder.conv1.", 1)
    if key.startswith("encoder.mid_block.resnets.0."):
        tail = key[len("encoder.mid_block.resnets.0.") :]
        return "encoder.middle.0." + _map_resnet_tail(tail)
    if key.startswith("encoder.mid_block.attentions.0."):
        return key.replace("encoder.mid_block.attentions.0.", "encoder.middle.1.", 1)
    if key.startswith("encoder.mid_block.resnets.1."):
        tail = key[len("encoder.mid_block.resnets.1.") :]
        return "encoder.middle.2." + _map_resnet_tail(tail)
    if key.startswith("encoder.norm_out."):
        return key.replace("encoder.norm_out.", "encoder.head.0.", 1)
    if key.startswith("encoder.conv_out."):
        return key.replace("encoder.conv_out.", "encoder.head.2.", 1)

    if key.startswith("encoder.down_blocks."):
        parts = key.split(".")
        if len(parts) >= 6 and parts[3] == "resnets":
            tail = ".".join(parts[5:])
            return f"encoder.downsamples.{parts[2]}.downsamples.{parts[4]}." + _map_resnet_tail(tail)
        if len(parts) >= 7 and parts[3] == "downsampler" and parts[4] == "resample":
            return f"encoder.downsamples.{parts[2]}.downsamples.2.resample.{parts[5]}." + ".".join(parts[6:])
        if len(parts) >= 6 and parts[3] == "downsampler" and parts[4] == "time_conv":
            return f"encoder.downsamples.{parts[2]}.downsamples.2.time_conv." + ".".join(parts[5:])

    if key.startswith("decoder.conv_in."):
        return key.replace("decoder.conv_in.", "decoder.conv1.", 1)
    if key.startswith("decoder.mid_block.resnets.0."):
        tail = key[len("decoder.mid_block.resnets.0.") :]
        return "decoder.middle.0." + _map_resnet_tail(tail)
    if key.startswith("decoder.mid_block.attentions.0."):
        return key.replace("decoder.mid_block.attentions.0.", "decoder.middle.1.", 1)
    if key.startswith("decoder.mid_block.resnets.1."):
        tail = key[len("decoder.mid_block.resnets.1.") :]
        return "decoder.middle.2." + _map_resnet_tail(tail)
    if key.startswith("decoder.norm_out."):
        return key.replace("decoder.norm_out.", "decoder.head.0.", 1)
    if key.startswith("decoder.conv_out."):
        return key.replace("decoder.conv_out.", "decoder.head.2.", 1)

    if key.startswith("decoder.up_blocks."):
        parts = key.split(".")
        if len(parts) >= 6 and parts[3] == "resnets":
            tail = ".".join(parts[5:])
            return f"decoder.upsamples.{parts[2]}.upsamples.{parts[4]}." + _map_resnet_tail(tail)
        if len(parts) >= 7 and parts[3] == "upsampler" and parts[4] == "resample":
            return f"decoder.upsamples.{parts[2]}.upsamples.3.resample.{parts[5]}." + ".".join(parts[6:])
        if len(parts) >= 6 and parts[3] == "upsampler" and parts[4] == "time_conv":
            return f"decoder.upsamples.{parts[2]}.upsamples.3.time_conv." + ".".join(parts[5:])

    return key


def _normalize_vae_state_dict(raw_state):
    state = _extract_checkpoint_state_dict(raw_state)
    norm = {}
    for key, value in state.items():
        normalized_key = _map_lightvae_key_to_wanvae(key)
        if normalized_key is None:
            continue
        norm[normalized_key] = value
    return norm


def infer_lightvae_pruning_rate_from_ckpt(vae_pth, full_decoder_conv1_out=1024):
    if vae_pth is None or not os.path.exists(vae_pth):
        return None
    try:
        raw_state = load_weights(vae_pth)
        state = _extract_checkpoint_state_dict(raw_state)
    except Exception as exc:
        logging.warning(f"Failed to load checkpoint for pruning-rate inference: {exc}")
        return None

    weight = None
    if isinstance(state, dict):
        if "decoder.conv_in.weight" in state:
            weight = state["decoder.conv_in.weight"]
        elif "decoder.conv1.weight" in state:
            weight = state["decoder.conv1.weight"]

    if weight is None:
        try:
            norm_state = _normalize_vae_state_dict(state)
            weight = norm_state.get("decoder.conv1.weight", None)
        except Exception:
            weight = None

    if weight is None or not hasattr(weight, "shape") or len(weight.shape) < 1:
        return None

    if full_decoder_conv1_out <= 0:
        return None
    pruning_rate = 1.0 - weight.shape[0] / full_decoder_conv1_out
    pruning_rate = max(0.0, min(0.99, pruning_rate))
    return round(pruning_rate, 6)


class CausalConv3d(nn.Conv3d):
    """
    Causal 3d convolution.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        pad_t, pad_h, pad_w = self.padding
        self._padding = (pad_w, pad_w, pad_h, pad_h, 2 * pad_t, 0)
        self._temporal_pad = 2 * pad_t
        # Keep spatial zero-padding native to nn.Conv3d to avoid allocating a padded 5D copy per conv.
        self.padding = (0, pad_h, pad_w)

    def forward(self, x, cache_x=None):
        pad_t = self._temporal_pad
        if cache_x is not None and pad_t > 0:
            cache_x = cache_x.to(x.device)
            x = torch.cat([cache_x, x], dim=2)
            pad_t -= cache_x.shape[2]
        if pad_t > 0:
            x = F.pad(x, (0, 0, 0, 0, pad_t, 0))

        return super().forward(x)


class RMS_norm(nn.Module):
    def __init__(self, dim, channel_first=True, images=True, bias=False):
        super().__init__()
        broadcastable_dims = (1, 1, 1) if not images else (1, 1)
        shape = (dim, *broadcastable_dims) if channel_first else (dim,)

        self.channel_first = channel_first
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else 0.0

    def forward(self, x):
        if self.channel_first:
            fused = try_fused_wan_rmsnorm(x, self.gamma, self.bias, scale=1.0, l2_norm=False, eps=1e-6, silu=False)
            if fused is not None:
                return fused
        dims = 1 if self.channel_first else -1
        # Match the official Wan2.2 VAE RMS normalization exactly.
        rms = (x.pow(2).mean(dims, keepdim=True) + 1e-6).sqrt()
        return (x / rms) * self.gamma + self.bias


class Upsample(nn.Upsample):
    def forward(self, x):
        """
        Fix bfloat16 support for nearest neighbor interpolation.
        """
        return super().forward(x).type_as(x)


class Resample(nn.Module):
    def __init__(self, dim, mode):
        assert mode in (
            "none",
            "upsample2d",
            "upsample3d",
            "downsample2d",
            "downsample3d",
        )
        super().__init__()
        self.dim = dim
        self.mode = mode

        # layers
        if mode == "upsample2d":
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim, 3, padding=1),
            )
        elif mode == "upsample3d":
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim, 3, padding=1),
                # nn.Conv2d(dim, dim//2, 3, padding=1)
            )
            self.time_conv = CausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
        elif mode == "downsample2d":
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
        elif mode == "downsample3d":
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
            self.time_conv = CausalConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))
        else:
            self.resample = nn.Identity()

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        b, c, t, h, w = x.size()
        if self.mode == "upsample3d":
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = "Rep"
                    feat_idx[0] += 1
                else:
                    cache_x = x[:, :, -CACHE_T:, :, :].clone()
                    if cache_x.shape[2] < 2 and feat_cache[idx] is not None and feat_cache[idx] != "Rep":
                        # cache last frame of last two chunk
                        cache_x = torch.cat(
                            [
                                feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device),
                                cache_x,
                            ],
                            dim=2,
                        )
                    if cache_x.shape[2] < 2 and feat_cache[idx] is not None and feat_cache[idx] == "Rep":
                        cache_x = torch.cat(
                            [torch.zeros_like(cache_x).to(cache_x.device), cache_x],
                            dim=2,
                        )
                    if feat_cache[idx] == "Rep":
                        x = self.time_conv(x)
                    else:
                        x = self.time_conv(x, feat_cache[idx])
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
                    x = x.reshape(b, 2, c, t, h, w)
                    x = torch.stack((x[:, 0, :, :, :, :], x[:, 1, :, :, :, :]), 3)
                    x = x.reshape(b, c, t * 2, h, w)
        t = x.shape[2]
        x = rearrange(x, "b c t h w -> (b t) c h w")
        x = self.resample(x)
        x = rearrange(x, "(b t) c h w -> b c t h w", t=t)

        if self.mode == "downsample3d":
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = x.clone()
                    feat_idx[0] += 1
                else:
                    cache_x = x[:, :, -1:, :, :].clone()
                    x = self.time_conv(torch.cat([feat_cache[idx][:, :, -1:, :, :], x], 2))
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
        return x

    def init_weight(self, conv):
        conv_weight = conv.weight.detach().clone()
        nn.init.zeros_(conv_weight)
        c1, c2, t, h, w = conv_weight.size()
        one_matrix = torch.eye(c1, c2)
        init_matrix = one_matrix
        nn.init.zeros_(conv_weight)
        conv_weight.data[:, :, 1, 0, 0] = init_matrix  # * 0.5
        conv.weight = nn.Parameter(conv_weight)
        nn.init.zeros_(conv.bias.data)

    def init_weight2(self, conv):
        conv_weight = conv.weight.data.detach().clone()
        nn.init.zeros_(conv_weight)
        c1, c2, t, h, w = conv_weight.size()
        init_matrix = torch.eye(c1 // 2, c2)
        conv_weight[: c1 // 2, :, -1, 0, 0] = init_matrix
        conv_weight[c1 // 2 :, :, -1, 0, 0] = init_matrix
        conv.weight = nn.Parameter(conv_weight)
        nn.init.zeros_(conv.bias.data)


class ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.0):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        # layers
        self.residual = nn.Sequential(
            RMS_norm(in_dim, images=False),
            nn.SiLU(),
            CausalConv3d(in_dim, out_dim, 3, padding=1),
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            nn.Dropout(dropout),
            CausalConv3d(out_dim, out_dim, 3, padding=1),
        )
        self.shortcut = CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        residual_in = x
        layers = self.residual
        i = 0
        n_layers = len(layers)
        while i < n_layers:
            layer = layers[i]
            if isinstance(layer, RMS_norm) and layer.channel_first and i + 1 < n_layers and type(layers[i + 1]) is nn.SiLU:
                fused = try_fused_wan_rmsnorm(x, layer.gamma, layer.bias, scale=1.0, l2_norm=False, eps=1e-6, silu=True)
                x = fused if fused is not None else layers[i + 1](layer(x))
                i += 2
                continue
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    # cache last frame of last two chunk
                    cache_x = torch.cat(
                        [
                            feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device),
                            cache_x,
                        ],
                        dim=2,
                    )
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
            i += 1
        h = self.shortcut(residual_in)
        del residual_in
        if not torch.is_grad_enabled() and not torch.compiler.is_compiling() and x.dtype == h.dtype:
            x.add_(h)
            return x
        return x + h


class AttentionBlock(nn.Module):
    """
    Causal self-attention with a single head.
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

        # layers
        self.norm = RMS_norm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

        # zero out the last layer params
        nn.init.zeros_(self.proj.weight)

    def forward(self, x):
        identity = x
        b, c, t, h, w = x.size()
        x = rearrange(x, "b c t h w -> (b t) c h w")
        x = self.norm(x)
        # compute query, key, value
        q, k, v = self.to_qkv(x).reshape(b * t, 1, c * 3, -1).permute(0, 1, 3, 2).contiguous().chunk(3, dim=-1)

        # apply attention
        x = F.scaled_dot_product_attention(
            q,
            k,
            v,
        )
        x = x.squeeze(1).permute(0, 2, 1).reshape(b * t, c, h, w)

        # output
        x = self.proj(x)
        x = rearrange(x, "(b t) c h w-> b c t h w", t=t)
        return x + identity


def patchify(x, patch_size):
    if patch_size == 1:
        return x

    if x.dim() == 6:
        x = x.squeeze(0)

    if x.dim() == 4:
        x = rearrange(x, "b c (h q) (w r) -> b (c r q) h w", q=patch_size, r=patch_size)
    elif x.dim() == 5:
        x = rearrange(
            x,
            "b c f (h q) (w r) -> b (c r q) f h w",
            q=patch_size,
            r=patch_size,
        )
    else:
        raise ValueError(f"Invalid input shape: {x.shape}")

    return x


def unpatchify(x, patch_size):
    if patch_size == 1:
        return x

    if x.dim() == 4:
        x = rearrange(x, "b (c r q) h w -> b c (h q) (w r)", q=patch_size, r=patch_size)
    elif x.dim() == 5:
        x = rearrange(
            x,
            "b (c r q) f h w -> b c f (h q) (w r)",
            q=patch_size,
            r=patch_size,
        )
    return x


class AvgDown3D(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        factor_t,
        factor_s=1,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = self.factor_t * self.factor_s * self.factor_s

        assert in_channels * self.factor % out_channels == 0
        self.group_size = in_channels * self.factor // out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
        pad = (0, 0, 0, 0, pad_t, 0)
        x = F.pad(x, pad)
        B, C, T, H, W = x.shape
        x = x.view(
            B,
            C,
            T // self.factor_t,
            self.factor_t,
            H // self.factor_s,
            self.factor_s,
            W // self.factor_s,
            self.factor_s,
        )
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        x = x.view(
            B,
            C * self.factor,
            T // self.factor_t,
            H // self.factor_s,
            W // self.factor_s,
        )
        x = x.view(
            B,
            self.out_channels,
            self.group_size,
            T // self.factor_t,
            H // self.factor_s,
            W // self.factor_s,
        )
        x = x.mean(dim=2)
        return x


class DupUp3D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        factor_t,
        factor_s=1,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = self.factor_t * self.factor_s * self.factor_s

        assert out_channels * self.factor % in_channels == 0
        self.repeats = out_channels * self.factor // in_channels

    def forward(self, x: torch.Tensor, first_chunk=False) -> torch.Tensor:
        x = x.repeat_interleave(self.repeats, dim=1)
        x = x.view(
            x.size(0),
            self.out_channels,
            self.factor_t,
            self.factor_s,
            self.factor_s,
            x.size(2),
            x.size(3),
            x.size(4),
        )
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        x = x.view(
            x.size(0),
            self.out_channels,
            x.size(2) * self.factor_t,
            x.size(4) * self.factor_s,
            x.size(6) * self.factor_s,
        )
        if first_chunk:
            x = x[:, :, self.factor_t - 1 :, :, :]
        return x


class Down_ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout, mult, temperal_downsample=False, down_flag=False):
        super().__init__()

        # Shortcut path with downsample
        self.avg_shortcut = AvgDown3D(
            in_dim,
            out_dim,
            factor_t=2 if temperal_downsample else 1,
            factor_s=2 if down_flag else 1,
        )

        # Main path with residual blocks and downsample
        downsamples = []
        for _ in range(mult):
            downsamples.append(ResidualBlock(in_dim, out_dim, dropout))
            in_dim = out_dim

        # Add the final downsample block
        if down_flag:
            mode = "downsample3d" if temperal_downsample else "downsample2d"
            downsamples.append(Resample(out_dim, mode=mode))

        self.downsamples = nn.Sequential(*downsamples)

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        x_copy = x.clone()
        for module in self.downsamples:
            x = module(x, feat_cache, feat_idx)

        return x + self.avg_shortcut(x_copy)


class Up_ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout, mult, temperal_upsample=False, up_flag=False):
        super().__init__()
        # Shortcut path with upsample
        if up_flag:
            self.avg_shortcut = DupUp3D(
                in_dim,
                out_dim,
                factor_t=2 if temperal_upsample else 1,
                factor_s=2 if up_flag else 1,
            )
        else:
            self.avg_shortcut = None

        # Main path with residual blocks and upsample
        upsamples = []
        for _ in range(mult):
            upsamples.append(ResidualBlock(in_dim, out_dim, dropout))
            in_dim = out_dim

        # Add the final upsample block
        if up_flag:
            mode = "upsample3d" if temperal_upsample else "upsample2d"
            upsamples.append(Resample(out_dim, mode=mode))

        self.upsamples = nn.Sequential(*upsamples)

    def forward(self, x, feat_cache=None, feat_idx=[0], first_chunk=False):
        x_main = x.clone()
        for module in self.upsamples:
            x_main = module(x_main, feat_cache, feat_idx)
        if self.avg_shortcut is not None:
            x_shortcut = self.avg_shortcut(x, first_chunk)
            return x_main + x_shortcut
        else:
            return x_main


class Encoder3d(nn.Module):
    def __init__(
        self,
        dim=128,
        z_dim=4,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temperal_downsample=[True, True, False],
        dropout=0.0,
    ):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_downsample = temperal_downsample

        # dimensions
        dims = [dim * u for u in [1] + dim_mult]
        scale = 1.0

        # init block
        self.conv1 = CausalConv3d(12, dims[0], 3, padding=1)

        # downsample blocks
        downsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            t_down_flag = temperal_downsample[i] if i < len(temperal_downsample) else False
            downsamples.append(
                Down_ResidualBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    dropout=dropout,
                    mult=num_res_blocks,
                    temperal_downsample=t_down_flag,
                    down_flag=i != len(dim_mult) - 1,
                )
            )
            scale /= 2.0
        self.downsamples = nn.Sequential(*downsamples)

        # middle blocks
        self.middle = nn.Sequential(
            ResidualBlock(out_dim, out_dim, dropout),
            AttentionBlock(out_dim),
            ResidualBlock(out_dim, out_dim, dropout),
        )

        # # output blocks
        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            CausalConv3d(out_dim, z_dim, 3, padding=1),
        )

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat(
                    [
                        feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device),
                        cache_x,
                    ],
                    dim=2,
                )
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)

        ## downsamples
        for layer in self.downsamples:
            if feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        ## middle
        for layer in self.middle:
            if isinstance(layer, ResidualBlock) and feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        ## head
        for layer in self.head:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = torch.cat(
                        [
                            feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device),
                            cache_x,
                        ],
                        dim=2,
                    )
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)

        return x


class Decoder3d(nn.Module):
    def __init__(
        self,
        dim=128,
        z_dim=4,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temperal_upsample=[False, True, True],
        dropout=0.0,
    ):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_upsample = temperal_upsample

        # dimensions
        dims = [dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
        scale = 1.0 / 2 ** (len(dim_mult) - 2)
        # init block
        self.conv1 = CausalConv3d(z_dim, dims[0], 3, padding=1)

        # middle blocks
        self.middle = nn.Sequential(
            ResidualBlock(dims[0], dims[0], dropout),
            AttentionBlock(dims[0]),
            ResidualBlock(dims[0], dims[0], dropout),
        )

        # upsample blocks
        upsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            t_up_flag = temperal_upsample[i] if i < len(temperal_upsample) else False
            upsamples.append(
                Up_ResidualBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    dropout=dropout,
                    mult=num_res_blocks + 1,
                    temperal_upsample=t_up_flag,
                    up_flag=i != len(dim_mult) - 1,
                )
            )
        self.upsamples = nn.Sequential(*upsamples)

        # output blocks
        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            CausalConv3d(out_dim, 12, 3, padding=1),
        )

    def width_slices(self, width, rank, world):
        """Compute valid-width tiles backwards from the output through each upsampling stage."""
        edges = [width * i // world for i in range(world + 1)]
        left, right = edges[rank : rank + 2]
        scales = [block.avg_shortcut.factor_s if block.avg_shortcut is not None else 1 for block in self.upsamples]
        halo = self.head[-1]._padding[0]
        halos = []
        for block, scale in reversed(list(zip(self.upsamples, scales))):
            # Nearest upsampling is followed by a spatial convolution. The residual
            # stack before it has causal 3D convolutions with symmetric spatial padding.
            halo += sum(layer.padding[-1] for layer in block.modules() if isinstance(layer, nn.Conv2d))
            halo = (halo + scale - 1) // scale
            halo += sum(layer._padding[0] for layer in block.modules() if isinstance(layer, CausalConv3d))
            halos.append(halo)

        offset = 0
        slices = []
        for halo, scale in zip(reversed(halos), scales):
            start = max(0, left - halo)
            slices.append(slice(start - offset, right + halo - offset))
            left, right, offset = left * scale, right * scale, start * scale
            edges = [x * scale for x in edges]
        slices.append(slice(left - offset, right - offset))
        # Unpatchify expands each output column by two.
        return slices, [2 * (end - start) for start, end in zip(edges, edges[1:])]

    def forward(self, x, feat_cache=None, feat_idx=[0], first_chunk=False, offload_cache=False, width_slices=None):
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat(
                    [
                        feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device),
                        cache_x,
                    ],
                    dim=2,
                )
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)

        for layer in self.middle:
            if isinstance(layer, ResidualBlock) and feat_cache is not None:
                idx = feat_idx[0]
                x = layer(x, feat_cache, feat_idx)
                if offload_cache:
                    for _idx in range(idx, feat_idx[0]):
                        if isinstance(feat_cache[_idx], torch.Tensor):
                            feat_cache[_idx] = feat_cache[_idx].cpu()
            else:
                x = layer(x)

        ## upsamples
        for i, layer in enumerate(self.upsamples):
            if width_slices:
                x = x[..., width_slices[i]].contiguous()
            if feat_cache is not None:
                idx = feat_idx[0]
                x = layer(x, feat_cache, feat_idx, first_chunk)
                if offload_cache:
                    for _idx in range(idx, feat_idx[0]):
                        if isinstance(feat_cache[_idx], torch.Tensor):
                            feat_cache[_idx] = feat_cache[_idx].cpu()
            else:
                x = layer(x)

        ## head
        for layer in self.head:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = torch.cat(
                        [
                            feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device),
                            cache_x,
                        ],
                        dim=2,
                    )
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x.cpu() if offload_cache else cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x[..., width_slices[-1]] if width_slices else x


def count_conv3d(model):
    count = 0
    for m in model.modules():
        if isinstance(m, CausalConv3d):
            count += 1
    return count


class WanVAE_(nn.Module):
    def __init__(
        self,
        dim=160,
        dec_dim=256,
        z_dim=16,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temperal_downsample=[True, True, False],
        dropout=0.0,
        pruning_rate=0.0,
    ):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_downsample = temperal_downsample
        self.temperal_upsample = temperal_downsample[::-1]

        dim = max(1, round(dim * (1.0 - pruning_rate)))
        dec_dim = max(1, round(dec_dim * (1.0 - pruning_rate)))

        # modules
        self.encoder = Encoder3d(
            dim,
            z_dim * 2,
            dim_mult,
            num_res_blocks,
            attn_scales,
            self.temperal_downsample,
            dropout,
        )
        self.conv1 = CausalConv3d(z_dim * 2, z_dim * 2, 1)
        self.conv2 = CausalConv3d(z_dim, z_dim, 1)
        self.decoder = Decoder3d(
            dec_dim,
            z_dim,
            dim_mult,
            num_res_blocks,
            attn_scales,
            self.temperal_upsample,
            dropout,
        )

    def forward(self, x, scale=[0, 1]):
        mu = self.encode(x, scale)
        x_recon = self.decode(mu, scale)
        return x_recon, mu

    def encode(self, x, scale, return_mu=False):
        self.clear_cache()
        x = patchify(x, patch_size=2)
        t = x.shape[2]
        iter_ = 1 + (t - 1) // 4
        for i in range(iter_):
            self._enc_conv_idx = [0]
            if i == 0:
                out = self.encoder(
                    x[:, :, :1, :, :],
                    feat_cache=self._enc_feat_map,
                    feat_idx=self._enc_conv_idx,
                )
            else:
                out_ = self.encoder(
                    x[:, :, 1 + 4 * (i - 1) : 1 + 4 * i, :, :],
                    feat_cache=self._enc_feat_map,
                    feat_idx=self._enc_conv_idx,
                )
                out = torch.cat([out, out_], 2)
        mu, log_var = self.conv1(out).chunk(2, dim=1)
        if isinstance(scale[0], torch.Tensor):
            mu = (mu - scale[0].view(1, self.z_dim, 1, 1, 1)) * scale[1].view(1, self.z_dim, 1, 1, 1)
        else:
            mu = (mu - scale[0]) * scale[1]
        self.clear_cache()
        if return_mu:
            return mu, log_var
        else:
            return mu

    def decode(self, z, scale, offload_cache=False):
        self.clear_cache()
        if isinstance(scale[0], torch.Tensor):
            z = z / scale[1].view(1, self.z_dim, 1, 1, 1) + scale[0].view(1, self.z_dim, 1, 1, 1)
        else:
            z = z / scale[1] + scale[0]
        iter_ = z.shape[2]
        x = self.conv2(z)
        chunks = []
        for i in range(iter_):
            self._conv_idx = [0]
            chunks.append(
                self.decoder(
                    x[:, :, i : i + 1, :, :],
                    feat_cache=self._feat_map,
                    feat_idx=self._conv_idx,
                    first_chunk=(i == 0),
                    offload_cache=offload_cache,
                )
            )
        out = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=2)
        out = unpatchify(out, patch_size=2)
        self.clear_cache()
        return out

    def cached_decode_withflag(self, z, scale, is_first, is_last, offload_cache=False, width_slices=None):
        if is_first:
            self.clear_cache()
        z = z / scale[1].view(1, self.z_dim, 1, 1, 1) + scale[0].view(1, self.z_dim, 1, 1, 1)
        x = self.conv2(z)
        frames = []
        for index in range(x.shape[2]):
            self._conv_idx = [0]
            frames.append(
                self.decoder(
                    x[:, :, index : index + 1], feat_cache=self._feat_map, feat_idx=self._conv_idx, first_chunk=is_first and index == 0, offload_cache=offload_cache, width_slices=width_slices
                )
            )
        images = unpatchify(torch.cat(frames, dim=2), patch_size=2)
        if is_last:
            self.clear_cache()
        return images

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return eps * std + mu

    def sample(self, imgs, deterministic=False, scale=[0, 1]):
        mu, log_var = self.encode(imgs, scale, return_mu=True)
        if deterministic:
            return mu
        std = torch.exp(0.5 * log_var.clamp(-30.0, 20.0))
        return mu + std * torch.randn_like(std), mu, log_var

    def clear_cache(self):
        self._conv_num = count_conv3d(self.decoder)
        self._conv_idx = [0]
        self._feat_map = [None] * self._conv_num
        # cache encode
        self._enc_conv_num = count_conv3d(self.encoder)
        self._enc_conv_idx = [0]
        self._enc_feat_map = [None] * self._enc_conv_num

    def encode_video(self, x, scale=[0, 1]):
        assert x.ndim == 5  # NTCHW
        assert x.shape[2] % 3 == 0
        x = x.transpose(1, 2)
        y = x.mul(2).sub_(1)
        y, mu, log_var = self.sample(y, scale=scale)
        return y.transpose(1, 2).to(x), mu, log_var

    def decode_video(self, x, scale=[0, 1]):
        assert x.ndim == 5  # NTCHW
        assert x.shape[2] % self.z_dim == 0
        x = x.transpose(1, 2)
        # B, C, T, H, W
        y = x
        y = self.decode(y, scale).clamp_(-1, 1)
        y = y.mul_(0.5).add_(0.5).clamp_(0, 1)  # NCTHW
        return y.transpose(1, 2).to(x)


def _video_vae(
    pretrained_path=None,
    z_dim=16,
    dim=160,
    device="cpu",
    cpu_offload=False,
    dtype=torch.float32,
    load_from_rank0=False,
    normalize_state_dict=False,
    strict=True,
    dummy_model=False,
    **kwargs,
):
    # params
    cfg = dict(
        dim=dim,
        z_dim=z_dim,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temperal_downsample=[True, True, True],
        dropout=0.0,
    )
    cfg.update(**kwargs)

    if dummy_model:
        logging.info("[DummyModel] Skipping VAE 2.2 weight loading, using random init")
        model = WanVAE_(**cfg)
    else:
        # init model
        with torch.device("meta"):
            model = WanVAE_(**cfg)

        # load checkpoint
        logging.info(f"loading {pretrained_path}")
        raw_state = load_weights(pretrained_path, cpu_offload=cpu_offload, load_from_rank0=load_from_rank0)
        weights_dict = _normalize_vae_state_dict(raw_state) if normalize_state_dict else raw_state
        for key in list(weights_dict.keys()):
            if hasattr(weights_dict[key], "dtype") and weights_dict[key].dtype != dtype:
                weights_dict[key] = weights_dict[key].to(dtype)
        if strict:
            model.load_state_dict(weights_dict, assign=True)
        else:
            missing, unexpected = model.load_state_dict(weights_dict, strict=False, assign=True)
            logging.info(f"VAE checkpoint loaded with strict=False (missing={len(missing)}, unexpected={len(unexpected)})")

    if use_channels_last_3d():
        convert_to_channels_last_3d(model)
        logging.info("VAE: Converted Conv3d weights to channels_last_3d format")

    return model


def get_wan22_vae_scale(dtype, device):
    """Return Wan2.2 latent normalization with the native VAE rounding order."""

    mean = torch.tensor(
        [
            -0.2289,
            -0.0052,
            -0.1323,
            -0.2339,
            -0.2799,
            0.0174,
            0.1838,
            0.1557,
            -0.1382,
            0.0542,
            0.2813,
            0.0891,
            0.1570,
            -0.0098,
            0.0375,
            -0.1825,
            -0.2246,
            -0.1207,
            -0.0698,
            0.5109,
            0.2665,
            -0.2108,
            -0.2158,
            0.2502,
            -0.2055,
            -0.0322,
            0.1109,
            0.1567,
            -0.0729,
            0.0899,
            -0.2799,
            -0.1230,
            -0.0313,
            -0.1649,
            0.0117,
            0.0723,
            -0.2839,
            -0.2083,
            -0.0520,
            0.3748,
            0.0152,
            0.1957,
            0.1433,
            -0.2944,
            0.3573,
            -0.0548,
            -0.1681,
            -0.0667,
        ],
        dtype=dtype,
        device=device,
    )
    std = torch.tensor(
        [
            0.4765,
            1.0364,
            0.4514,
            1.1677,
            0.5313,
            0.4990,
            0.4818,
            0.5013,
            0.8158,
            1.0344,
            0.5894,
            1.0901,
            0.6885,
            0.6165,
            0.8454,
            0.4978,
            0.5759,
            0.3523,
            0.7135,
            0.6804,
            0.5833,
            1.4146,
            0.8986,
            0.5659,
            0.7069,
            0.5338,
            0.4889,
            0.4917,
            0.4069,
            0.4999,
            0.6866,
            0.4093,
            0.5709,
            0.6065,
            0.6415,
            0.4944,
            0.5726,
            1.2042,
            0.5458,
            1.6887,
            0.3971,
            1.0600,
            0.3943,
            0.5537,
            0.5444,
            0.4089,
            0.7468,
            0.7744,
        ],
        dtype=dtype,
        device=device,
    )
    return mean, std, 1.0 / std


class Wan2_2_VAE:
    def __init__(
        self,
        z_dim=48,
        c_dim=160,
        vae_path=None,
        dim_mult=[1, 2, 4, 4],
        temperal_downsample=[False, True, True],
        dtype=torch.float,
        device="cuda",
        cpu_offload=False,
        offload_cache=False,
        load_from_rank0=False,
        vae_type="wan2.2",
        lightvae_pruning_rate=None,
        lightvae_encoder_vae_pth=None,
        dummy_model=False,
        **kwargs,
    ):
        self.dtype = dtype
        self.device = device
        self.cpu_offload = cpu_offload
        self.offload_cache = offload_cache
        self.vae_type = vae_type
        self.encoder_model = None

        self.mean, self.std, self.inv_std = get_wan22_vae_scale(dtype, device)
        self.scale = [self.mean, self.inv_std]
        if self.vae_type == "wan2.2":
            self.model = (
                _video_vae(
                    pretrained_path=vae_path,
                    z_dim=z_dim,
                    dim=c_dim,
                    dim_mult=dim_mult,
                    temperal_downsample=temperal_downsample,
                    cpu_offload=cpu_offload,
                    dtype=dtype,
                    load_from_rank0=load_from_rank0,
                    normalize_state_dict=False,
                    strict=True,
                    pruning_rate=0.0,
                    dummy_model=dummy_model,
                )
                .eval()
                .requires_grad_(False)
                .to(device)
                .to(dtype)
            )
        elif self.vae_type == "mg_lightvae":
            resolved_pruning_rate = lightvae_pruning_rate
            if resolved_pruning_rate is None:
                resolved_pruning_rate = infer_lightvae_pruning_rate_from_ckpt(vae_path)
                if resolved_pruning_rate is None:
                    resolved_pruning_rate = 0.75
                    logging.warning("Unable to infer LightVAE pruning rate from checkpoint; fallback to 0.75.")

            teacher_vae_path = lightvae_encoder_vae_pth or vae_path
            logging.info(f"Loading mg_lightvae decoder from {vae_path} (pruning_rate={resolved_pruning_rate}), while keeping teacher encoder from {teacher_vae_path}.")
            self.encoder_model = (
                _video_vae(
                    pretrained_path=teacher_vae_path,
                    z_dim=z_dim,
                    dim=c_dim,
                    dim_mult=dim_mult,
                    temperal_downsample=temperal_downsample,
                    cpu_offload=cpu_offload,
                    dtype=dtype,
                    load_from_rank0=load_from_rank0,
                    normalize_state_dict=True,
                    strict=False,
                    pruning_rate=0.0,
                    dummy_model=dummy_model,
                )
                .eval()
                .requires_grad_(False)
                .to(device)
                .to(dtype)
            )
            self.model = (
                _video_vae(
                    pretrained_path=vae_path,
                    z_dim=z_dim,
                    dim=c_dim,
                    dim_mult=dim_mult,
                    temperal_downsample=temperal_downsample,
                    cpu_offload=cpu_offload,
                    dtype=dtype,
                    load_from_rank0=load_from_rank0,
                    normalize_state_dict=True,
                    strict=False,
                    pruning_rate=resolved_pruning_rate,
                    dummy_model=dummy_model,
                )
                .eval()
                .requires_grad_(False)
                .to(device)
                .to(dtype)
            )
        else:
            raise ValueError(f"Unsupported vae_type: {self.vae_type}")

    def compile_encoder(self):
        from .vae import _CompiledVaeComponent

        owner = self.encoder_model if self.encoder_model is not None else self.model
        if not isinstance(owner.encoder, _CompiledVaeComponent):
            owner.encoder = _CompiledVaeComponent(owner.encoder)

    def compile_decoder(self):
        from .vae import _CompiledVaeComponent

        if not isinstance(self.model.decoder, _CompiledVaeComponent):
            self.model.decoder = _CompiledVaeComponent(self.model.decoder)

    def compile(self):
        self.compile_encoder()
        self.compile_decoder()

    def to_cpu(self):
        if self.encoder_model is not None:
            self.encoder_model.encoder = self.encoder_model.encoder.to("cpu")
            self.encoder_model.decoder = self.encoder_model.decoder.to("cpu")
            self.encoder_model = self.encoder_model.to("cpu")
        self.model.encoder = self.model.encoder.to("cpu")
        self.model.decoder = self.model.decoder.to("cpu")
        self.model = self.model.to("cpu")
        self.mean = self.mean.cpu()
        self.inv_std = self.inv_std.cpu()
        self.scale = [self.mean, self.inv_std]

    def to_cuda(self):
        if self.encoder_model is not None:
            self.encoder_model.encoder = self.encoder_model.encoder.to(AI_DEVICE)
            self.encoder_model.decoder = self.encoder_model.decoder.to(AI_DEVICE)
            self.encoder_model = self.encoder_model.to(AI_DEVICE)
        self.model.encoder = self.model.encoder.to(AI_DEVICE)
        self.model.decoder = self.model.decoder.to(AI_DEVICE)
        self.model = self.model.to(AI_DEVICE)
        self.mean = self.mean.to(AI_DEVICE)
        self.inv_std = self.inv_std.to(AI_DEVICE)
        self.scale = [self.mean, self.inv_std]

    def encode(self, video):
        if self.cpu_offload:
            self.to_cuda()
        encode_model = self.encoder_model if self.vae_type == "mg_lightvae" and self.encoder_model is not None else self.model
        out = encode_model.encode(video, self.scale).float().squeeze(0)
        if self.cpu_offload:
            self.to_cpu()
        return out

    def decode(self, zs):
        if self.cpu_offload:
            self.to_cuda()
        images = self.model.decode(zs.unsqueeze(0), self.scale, offload_cache=self.offload_cache if self.cpu_offload else False).float().clamp_(-1, 1)
        if self.cpu_offload:
            images = images.cpu().float()
            self.to_cpu()
        return images

    def get_decode_state(self):
        return torch.utils._pytree.tree_map_only(torch.Tensor, torch.clone, self.model._feat_map)

    def set_decode_state(self, state):
        self.model._feat_map = torch.utils._pytree.tree_map_only(torch.Tensor, torch.clone, state)

    def reset_decode_state(self):
        self.model.clear_cache()

    def cached_decode_withflag(self, zs, is_first, is_last):
        if self.cpu_offload:
            self.to_cuda()
        images = self.model.cached_decode_withflag(zs.unsqueeze(0), self.scale, is_first, is_last, offload_cache=self.offload_cache if self.cpu_offload else False).float().clamp_(-1, 1)
        if self.cpu_offload:
            images = images.cpu()
            self.to_cpu()
        return images

    def encode_video(self, vid):
        encode_model = self.encoder_model if self.vae_type == "mg_lightvae" and self.encoder_model is not None else self.model
        return encode_model.encode_video(vid)

    def decode_video(self, vid_enc):
        return self.model.decode_video(vid_enc)
