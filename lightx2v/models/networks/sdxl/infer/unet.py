"""SDXL base UNet: residual CNN, spatial transformers and conditioning."""

import torch
import torch.nn.functional as F

from lightx2v.common.ops.attn.torch_sdpa import TorchSDPAWeight
from lightx2v.models.networks.hunyuan_image3.infer.utils import timestep_embedding
from lightx2v_platform.registry_factory import PLATFORM_ATTN_WEIGHT_REGISTER


def group_norm(w, p, x, eps=1e-5):
    weight, bias = w.group_norm(p)
    with torch.autocast(x.device.type, enabled=False):
        return F.group_norm(x.float(), 32, weight, bias, eps).to(x.dtype)


def resnet(w, p, x, temb=None, eps=1e-5):
    y = w.conv(p + ".conv1", padding=1).apply(F.silu(group_norm(w, p + ".norm1", x, eps)))
    if temb is not None:
        y = y + w.linear(p + ".time_emb_proj")(F.silu(temb))[:, :, None, None]
    y = w.conv(p + ".conv2", padding=1).apply(F.silu(group_norm(w, p + ".norm2", y, eps)))
    if p + ".conv_shortcut.weight" in w.tensors:
        x = w.conv(p + ".conv_shortcut").apply(x)
    return x + y


def geglu(x):
    value, gate = x.chunk(2, dim=-1)
    return value * F.gelu(gate)


class SDXLUNetInfer:
    def __init__(self, config, ops=None):
        self.config = config
        self.attention = ops.attention_cls() if ops else PLATFORM_ATTN_WEIGHT_REGISTER.get("sdxl_unet", TorchSDPAWeight)()
        self.geglu = ops.geglu if ops else geglu
        self.memory_format = ops.memory_format if ops else torch.contiguous_format

    def attend(self, w, p, x, context, heads, cross_kv=None):
        b, n, c = x.shape
        q = w.linear(p + ".to_q")(x).reshape(b, n, heads, -1)
        if cross_kv is not None and p in cross_kv:
            k, v = cross_kv[p]
        else:
            k, v = [w.linear(p + ".to_" + t)(context).reshape(b, context.shape[1], heads, -1) for t in ("k", "v")]
            if cross_kv is not None:
                cross_kv[p] = (k, v)
        y = self.attention.apply(q, k, v).reshape(b, n, c)
        return w.linear(p + ".to_out.0")(y)

    def spatial_transformer(self, w, p, x, context, heads, depth, cross_kv, block_ops=None):
        residual = x
        x = group_norm(w, p + ".norm", x, 1e-6)
        b, c, h, width = x.shape
        x = w.linear(p + ".proj_in")(x.flatten(2).transpose(1, 2))
        for j in range(depth):
            q = p + f".transformer_blocks.{j}"
            y = w.norm(q + ".norm1").apply(x)
            x = x + self.attend(w, q + ".attn1", y, y, heads)
            if block_ops is None:
                if hasattr(cross_kv, "cross"):
                    x = cross_kv.cross(self, w, q, x, context, heads)
                else:
                    y = w.norm(q + ".norm2").apply(x)
                    x = x + self.attend(w, q + ".attn2", y, context, heads, cross_kv)
                y = self.geglu(w.linear(q + ".ff.net.0.proj")(w.norm(q + ".norm3").apply(x)))
            else:
                x = block_ops.cross_residual(self.attend, w, q, x, context, heads)
                y = block_ops.project_geglu(w, q, x)
            x = x + w.linear(q + ".ff.net.2")(y)
        return w.linear(p + ".proj_out")(x).transpose(1, 2).reshape(b, c, h, width).contiguous(memory_format=self.memory_format) + residual

    def infer(self, w, sample, timestep, context, pooled, time_ids, cross_kv=None, block_ops=None):
        cfg = self.config
        t = timestep_embedding(timestep.expand(sample.shape[0]), 320).to(sample.dtype)
        temb = w.linear("time_embedding.linear_2")(F.silu(w.linear("time_embedding.linear_1")(t)))
        extra = timestep_embedding(time_ids.flatten(), 256).reshape(sample.shape[0], -1).to(sample.dtype)
        extra = torch.cat((pooled, extra), dim=-1)
        temb = temb + w.linear("add_embedding.linear_2")(F.silu(w.linear("add_embedding.linear_1")(extra)))
        if self.memory_format == torch.channels_last:
            sample = sample.contiguous(memory_format=self.memory_format)
        x = w.conv("conv_in", padding=1).apply(sample)
        cache = cross_kv if hasattr(cross_kv, "advance") else None
        if cache is not None:
            cache.advance()
        reuse = cache is not None and cache.reuse
        skips = [x]
        for i in range(3):
            p = f"down_blocks.{i}"
            for j in range(2):
                x = resnet(w, p + f".resnets.{j}", x, temb)
                if i > 0:
                    x = self.spatial_transformer(w, p + f".attentions.{j}", x, context, cfg["attention_head_dim"][i], cfg["transformer_layers_per_block"][i], cross_kv, block_ops)
                skips.append(x)
            # The 64x64 features feed the remaining fresh skip connections.
            if i == 1 and reuse:
                break
            if i < 2:
                x = w.conv(p + ".downsamplers.0.conv", stride=2, padding=1).apply(x)
                skips.append(x)
        if reuse:
            x = cache.coarse
            cache.coarse = None
        else:
            x = resnet(w, "mid_block.resnets.0", x, temb)
            x = self.spatial_transformer(w, "mid_block.attentions.0", x, context, cfg["attention_head_dim"][-1], cfg["transformer_layers_per_block"][-1], cross_kv, block_ops)
            x = resnet(w, "mid_block.resnets.1", x, temb)
        for i in range(1 if reuse else 0, 3):
            p = f"up_blocks.{i}"
            for j in range(3):
                x = resnet(w, p + f".resnets.{j}", torch.cat((x, skips.pop()), dim=1), temb)
                if i < 2:
                    x = self.spatial_transformer(w, p + f".attentions.{j}", x, context, cfg["attention_head_dim"][2 - i], cfg["transformer_layers_per_block"][2 - i], cross_kv, block_ops)
            if i < 2:
                x = w.conv(p + ".upsamplers.0.conv", padding=1).apply(F.interpolate(x, size=skips[-1].shape[-2:], mode="nearest"))
                if i == 0 and cache is not None and cache.save:
                    cache.coarse = x
        return w.conv("conv_out", padding=1).apply(F.silu(group_norm(w, "conv_norm_out", x)))
