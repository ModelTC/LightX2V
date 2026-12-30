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


def residual_norm(x, delta, norm):
    x = x + delta
    return x, norm.apply(x)


class SDXLUNetInfer:
    def __init__(self, config, *, attention=None, activation=geglu, add_norm=residual_norm, memory_format=torch.contiguous_format):
        self.config = config
        self.attention = attention or PLATFORM_ATTN_WEIGHT_REGISTER.get("sdxl_unet", TorchSDPAWeight)()
        self.geglu = activation
        self.add_norm = add_norm
        self.memory_format = memory_format

    @staticmethod
    def project_kv(w, name, context, heads):
        return tuple(w.linear(name + ".to_" + kind)(context).reshape(*context.shape[:2], heads, -1) for kind in ("k", "v"))

    def attend(self, w, p, x, context, heads, cross_kv=None):
        b, n, c = x.shape
        q = w.linear(p + ".to_q")(x).reshape(b, n, heads, -1)
        if cross_kv is not None and p in cross_kv:
            k, v = cross_kv[p]
        else:
            k, v = self.project_kv(w, p, context, heads)
            if cross_kv is not None:
                cross_kv[p] = (k, v)
        y = self.attention.apply(q, k, v).reshape(b, n, c)
        return w.linear(p + ".to_out.0")(y)

    def spatial_transformer(self, w, p, x, context, heads, depth, state):
        residual = x
        x = group_norm(w, p + ".norm", x, 1e-6)
        x = w.linear(p + ".proj_in")(x.flatten(2).transpose(1, 2))
        root = p + ".transformer_blocks."
        y = w.norm(root + "0.norm1").apply(x)
        for j in range(depth):
            block = root + str(j)
            delta = self.attend(w, block + ".attn1", y, y, heads)
            name = block + ".attn2"
            if state.zero_cfg and name + ".to_v.bias" not in w.tensors:
                x = state.cross_residual(self, w, block, x + delta, context, heads)
                y = w.norm(block + ".norm3").apply(x)
            else:
                x, y = self.add_norm(x, delta, w.norm(block + ".norm2"))
                delta = self.attend(w, name, y, context, heads, state.kv)
                x, y = self.add_norm(x, delta, w.norm(block + ".norm3"))

            hidden = state.project_geglu(w, block, y, self.geglu)
            delta = w.linear(block + ".ff.net.2")(hidden)
            if j + 1 < depth:
                x, y = self.add_norm(x, delta, w.norm(root + str(j + 1) + ".norm1"))
            else:
                x = x + delta
        return w.linear(p + ".proj_out")(x).transpose(1, 2).reshape_as(residual).contiguous(memory_format=self.memory_format) + residual

    def infer(self, w, sample, timestep, context, pooled, time_ids, state, step):
        cfg = self.config
        t = timestep_embedding(timestep.expand(sample.shape[0]), 320).to(sample.dtype)
        temb = w.linear("time_embedding.linear_2")(F.silu(w.linear("time_embedding.linear_1")(t)))
        extra = timestep_embedding(time_ids.flatten(), 256).reshape(sample.shape[0], -1).to(sample.dtype)
        extra = torch.cat((pooled, extra), dim=-1)
        temb = temb + w.linear("add_embedding.linear_2")(F.silu(w.linear("add_embedding.linear_1")(extra)))
        if self.memory_format == torch.channels_last:
            sample = sample.contiguous(memory_format=self.memory_format)
        x = w.conv("conv_in", padding=1).apply(sample)
        reuse = step in state.reuse_steps and state.coarse is not None
        skips = [x]
        for i in range(3):
            p = f"down_blocks.{i}"
            for j in range(2):
                x = resnet(w, p + f".resnets.{j}", x, temb)
                if i > 0:
                    x = self.spatial_transformer(w, p + f".attentions.{j}", x, context, cfg["attention_head_dim"][i], cfg["transformer_layers_per_block"][i], state)
                skips.append(x)
            # The 64x64 features feed the remaining fresh skip connections.
            if i == 1 and reuse:
                break
            if i < 2:
                x = w.conv(p + ".downsamplers.0.conv", stride=2, padding=1).apply(x)
                skips.append(x)
        if reuse:
            x = state.coarse
            state.coarse = None
        else:
            x = resnet(w, "mid_block.resnets.0", x, temb)
            x = self.spatial_transformer(w, "mid_block.attentions.0", x, context, cfg["attention_head_dim"][-1], cfg["transformer_layers_per_block"][-1], state)
            x = resnet(w, "mid_block.resnets.1", x, temb)
        for i in range(1 if reuse else 0, 3):
            p = f"up_blocks.{i}"
            for j in range(3):
                x = resnet(w, p + f".resnets.{j}", torch.cat((x, skips.pop()), dim=1), temb)
                if i < 2:
                    x = self.spatial_transformer(w, p + f".attentions.{j}", x, context, cfg["attention_head_dim"][2 - i], cfg["transformer_layers_per_block"][2 - i], state)
            if i < 2:
                x = w.conv(p + ".upsamplers.0.conv", padding=1).apply(F.interpolate(x, size=skips[-1].shape[-2:], mode="nearest"))
                if i == 0 and step + 1 in state.reuse_steps:
                    state.coarse = x
        return w.conv("conv_out", padding=1).apply(F.silu(group_norm(w, "conv_norm_out", x)))
