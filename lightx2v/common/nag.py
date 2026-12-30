"""Normalized Attention Guidance for channel-last attention outputs."""

from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class NAG:
    """Normalized attention guidance for the positive text-attention branch."""

    scale: float = 5.0
    tau: float = 2.5
    alpha: float = 0.25
    sigma_end: float = 0.0
    negative_prompt: str | dict[str, str] = "Subtitles appear at the bottom of the screen."

    @classmethod
    def get_negative_prompt(cls, config):
        """Resolve the NAG prompt without loading the model."""
        prompt = config.get("nag", {}).get("negative_prompt")
        return cls.negative_prompt if prompt is None else prompt

    @classmethod
    def from_config(cls, config):
        if not config.get("enable_nag", False):
            return None

        options = {**config.get("nag", {}), "negative_prompt": cls.get_negative_prompt(config)}
        return cls(**options)

    def active_steps(self, sigmas):
        return (sigmas >= self.sigma_end).tolist()

    def apply(self, positive, negative, *, tp_group=None):
        """Clip per query over all channels. Only channel shards share a TP group."""
        # Keep the workspace private even when no dtype conversion is needed.
        guided = negative.to(dtype=torch.float32, copy=True)
        guided.sub_(positive).mul_(1 - self.scale).add_(positive)

        pos_norm = torch.linalg.vector_norm(positive, ord=1, dim=-1, keepdim=True, dtype=torch.float32)
        guided_norm = torch.linalg.vector_norm(guided, ord=1, dim=-1, keepdim=True)
        if tp_group is not None:
            norms = torch.stack((pos_norm, guided_norm))
            dist.all_reduce(norms, group=tp_group)
            pos_norm, guided_norm = norms.unbind()

        # Zero rows already satisfy the bound.
        clip = (self.tau * pos_norm / guided_norm.masked_fill(guided_norm == 0, 1)).clamp_max(1)
        guided.mul_(clip * self.alpha).add_(positive, alpha=1 - self.alpha)
        return guided.to(positive.dtype)
