# Source port; attribution and licensing: see LICENSE.md and THIRD_PARTY_LICENSES.txt.
from dataclasses import dataclass

import torch
from torch import nn

from .config import BaseModule


class GEGLU(nn.Module):
    """
    A variant of the gated linear unit activation function from https://arxiv.org/abs/2002.05202.

    Parameters:
        dim_in (`int`): The number of channels in the input.
        dim_out (`int`): The number of channels in the output.
    """

    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2)


class CrossAttention(nn.Module):
    def __init__(self, dim, kv_dim=None, num_heads=16, qkv_bias=False):
        super().__init__()
        self.num_heads = num_heads
        kv_dim = dim if not kv_dim else kv_dim
        self.wq = nn.Linear(dim, dim, bias=qkv_bias)
        self.wk = nn.Linear(kv_dim, dim, bias=qkv_bias)
        self.wv = nn.Linear(kv_dim, dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)


class FeedForward(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        inner_dim = 4 * dim
        # Preserve checkpoint keys. net.1 was a parameter-free dropout.
        self.net = nn.ModuleDict({"0": GEGLU(dim, inner_dim), "2": nn.Linear(inner_dim, dim)})


class BasicBlock(nn.Module):
    def __init__(self, dim: int, kv_dim: int | None = None, num_heads: int = 16, qkv_bias: bool = False):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn1 = CrossAttention(dim, kv_dim=dim, num_heads=num_heads, qkv_bias=qkv_bias)
        self.norm2 = nn.LayerNorm(dim)
        self.attn2 = CrossAttention(dim, kv_dim=kv_dim, num_heads=num_heads, qkv_bias=qkv_bias)
        self.norm3 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim)


class FuseBlock(nn.Module):
    """
    Fuse X in to Z with cross attention
    """

    def __init__(self, dim_z: int, dim_x: int, num_heads: int = 16, qkv_bias: bool = False, norm_x_input: bool = True):
        super().__init__()
        self.norm_x = nn.LayerNorm(dim_x) if norm_x_input else nn.Identity()
        self.attn = CrossAttention(dim_z, kv_dim=dim_x, num_heads=num_heads, qkv_bias=qkv_bias)
        self.norm_z1 = nn.LayerNorm(dim_z)
        self.norm_z2 = nn.LayerNorm(dim_z)
        self.ff = FeedForward(dim_z)


class TwoStreamBlock(nn.Module):
    def __init__(
        self,
        dim_latent: int,
        dim_input: int,
        num_basic_blocks: int = 4,
        num_heads: int = 16,
        qkv_bias: bool = False,
        norm_x_input: bool = True,
        dim_cross: int | None = None,
    ):
        super().__init__()
        self.fuse_block_in = FuseBlock(dim_latent, dim_input, num_heads=num_heads, qkv_bias=qkv_bias, norm_x_input=norm_x_input)
        self.transformer_block = nn.ModuleList([BasicBlock(dim_latent, kv_dim=dim_cross, num_heads=num_heads, qkv_bias=qkv_bias) for _ in range(num_basic_blocks)])
        self.fuse_block_out = FuseBlock(dim_input, dim_latent, num_heads=num_heads, qkv_bias=qkv_bias, norm_x_input=norm_x_input)


class TwoStreamInterleaveTransformer(BaseModule):
    @dataclass
    class Config(BaseModule.Config):
        num_attention_heads: int = 16
        attention_head_dim: int = 64
        raw_triplane_channels: int = 1024
        triplane_channels: int = 1024
        raw_image_channels: int = 1024
        num_latents: int = 1792
        num_blocks: int = 4
        num_basic_blocks: int = 3
        dropout: float = 0.0  # Accepted by the upstream checkpoint schema.
        latent_init_std: float = 0.02
        norm_num_groups: int = 32
        attention_bias: bool = False
        norm_x_input: bool = False
        cross_attention_dim: int = 1024
        mix_latent: bool = True

    cfg: Config

    def configure(self) -> None:
        self.mix_latent = self.cfg.mix_latent
        self.num_attention_heads = self.cfg.num_attention_heads
        self.attention_head_dim = self.cfg.attention_head_dim
        self.num_latents = self.cfg.num_latents
        self.latent_dim = self.num_attention_heads * self.attention_head_dim
        if self.cfg.norm_num_groups > 0:
            self.norm_triplane = torch.nn.GroupNorm(num_groups=self.cfg.norm_num_groups, num_channels=self.cfg.raw_triplane_channels, eps=1e-06, affine=True)
        else:
            self.norm_triplane = nn.LayerNorm(self.cfg.raw_triplane_channels)
        self.proj_triplane = nn.Linear(self.cfg.raw_triplane_channels, self.cfg.triplane_channels)
        if self.mix_latent:
            self.norm_image = nn.LayerNorm(self.cfg.raw_image_channels)
            self.proj_image = nn.Linear(self.cfg.raw_image_channels, self.latent_dim)
        self.norm_latent = nn.LayerNorm(self.latent_dim)
        self.proj_latent = nn.Linear(self.latent_dim, self.latent_dim)
        self.latent_init = nn.Parameter(torch.zeros(1, self.num_latents, self.latent_dim))
        nn.init.normal_(self.latent_init, std=self.cfg.latent_init_std)
        self.main_blocks = nn.ModuleList(
            [
                TwoStreamBlock(
                    self.latent_dim,
                    self.cfg.triplane_channels,
                    num_basic_blocks=self.cfg.num_basic_blocks,
                    num_heads=self.num_attention_heads,
                    qkv_bias=self.cfg.attention_bias,
                    norm_x_input=self.cfg.norm_x_input,
                    dim_cross=self.cfg.cross_attention_dim,
                )
                for _ in range(self.cfg.num_blocks)
            ]
        )
        self.proj_out = nn.Linear(self.cfg.triplane_channels, self.cfg.raw_triplane_channels)
