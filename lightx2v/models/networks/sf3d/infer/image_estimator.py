# Adapted from Stability AI Stable Fast 3D; see LICENSE.md and THIRD_PARTY_LICENSES.txt.
from __future__ import annotations

import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor, nn
from torchvision.transforms import Normalize

from .network import get_activation
from .vision import openclip_image


def _normal(mean, variance, bias):
    scale = F.softplus(variance)
    if mean.shape[-1] == 1:
        return torch.distributions.Normal(mean + bias, scale)
    return torch.distributions.MultivariateNormal(mean + bias, scale.diag_embed())


def _beta(alpha, beta, bias):
    return torch.distributions.Beta(F.softplus(alpha + bias), F.softplus(beta + bias))


_DISTRIBUTIONS = {"normal": _normal, "beta": _beta}
_STATISTICS = {
    "mean": lambda dist: dist.mean,
    "mode": lambda dist: dist.mode,
    "sample": lambda dist: dist.sample(),
    "sample_mean": lambda dist: dist.sample([10]).mean(-1),
}


def infer_image_estimator(weights, cond_image: Float[Tensor, "B 1 H W 3"]) -> dict:
    cond_image = nn.functional.interpolate(cond_image.flatten(0, 1).permute(0, 3, 1, 2).contiguous(), size=(224, 224), mode="bilinear", align_corners=False)
    cond_image = Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711))(cond_image)
    fast = getattr(weights, "mlu_fast", None)
    if fast is not None and fast.clip:
        image_features = fast.clip_image(openclip_image, weights.visual_weights, cond_image)
    else:
        image_features = openclip_image(weights.visual_weights, cond_image)
    distribution = _DISTRIBUTIONS[weights.cfg.distribution]
    statistic = _STATISTICS[weights.cfg.distribution_eval]
    outputs = {}
    for head in weights.cfg.heads:
        shared, first, second = weights.heads[head.name]
        features = shared(image_features)
        # Keep distribution parameters and statistics in FP32.
        dist = distribution(first(features).squeeze(-1).float(), second(features).squeeze(-1).float(), head.output_bias)
        value = get_activation(head.output_activation)(statistic(dist))
        if head.shape:
            value = value.reshape(*head.shape)
        key = f"decoder_{head.name}" if head.add_to_decoder_features else head.name
        outputs[key] = value
        outputs[f"{head.name}_dist"] = dist
    return outputs
