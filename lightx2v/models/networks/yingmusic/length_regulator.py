"""YingMusic's learned F0-conditioned content and fine-grained timbre adaptor."""

import math

import torch
import torch.nn.functional as F


class LengthRegulator:
    def __init__(self, state, config, device):
        self.config = config
        self.state = {k: v.to(device) for k, v in state.items()}

    def project(self, name, x):
        return F.linear(x, self.state[name + ".weight"], self.state[name + ".bias"])

    def infer(self, content, frames, f0, style):
        x = self.project("content_in_proj", content).transpose(1, 2).contiguous()
        x = F.interpolate(x, size=frames, mode="nearest")
        bins = self.config["n_f0_bins"]
        lower, upper = 1127 * math.log(1 + 50 / 700), 1127 * math.log(1 + 1100 / 700)
        mel = 1127 * (1 + f0 / 700).log()
        a = (bins - 2) / (upper - lower)
        coarse = torch.where(mel > 0, mel * a - (lower * a - 1), mel).round().long()
        # Preserve upstream's two successive masks (out-of-range high F0 maps to 0).
        coarse = torch.where(coarse < 1, 1, coarse)
        coarse = torch.where(coarse < bins, coarse, 0)
        pitch = F.embedding(coarse, self.state["f0_embedding.weight"]).transpose(1, 2).contiguous()
        pitch = F.interpolate(pitch, size=frames, mode="nearest")
        x = x + pitch
        f0_style = self.project("f0_to_style_proj", pitch.transpose(1, 2).contiguous())
        style_seq = style[:, None, :].repeat(1, frames, 1)
        residual = self.project("f02style_mlp.2", F.mish(self.project("f02style_mlp.0", torch.cat((style_seq, f0_style), -1)))).tanh()
        style_rms = (style.pow(2).mean(-1, keepdim=True).clamp_min(1e-6)).sqrt()
        residual_rms = residual.pow(2).mean(-1, keepdim=True).clamp_min(1e-6).sqrt().sum(1, keepdim=True) / frames
        scale = (self.state["residual_alpha"] * style_rms[:, None, :] / residual_rms.clamp_min(1e-6)).clamp(max=1.0)
        voiced = F.interpolate((f0 > 0).float().unsqueeze(1), size=frames, mode="nearest").transpose(1, 2)
        residual = residual * scale * voiced
        count = len(self.config["sampling_ratios"])
        for i in range(count):
            p = f"model.{i * 3}"
            x = F.conv1d(x, self.state[p + ".weight"], self.state[p + ".bias"], padding=1)
            p = f"model.{i * 3 + 1}"
            x = F.mish(F.group_norm(x, 1, self.state[p + ".weight"], self.state[p + ".bias"]))
        p = f"model.{count * 3}"
        x = F.conv1d(x, self.state[p + ".weight"], self.state[p + ".bias"])
        return x.transpose(1, 2).contiguous(), residual
