# Adapted from Stability AI Stable Fast 3D; see LICENSE.md and THIRD_PARTY_LICENSES.txt.
from __future__ import annotations

import torch


def infer_camera(weights, **kwargs):
    cond_tensors = []
    for cond_name in weights.cfg.conditions:
        cond = kwargs[cond_name]
        cond_tensors.append(cond.view(*cond.shape[:2], -1))
    cond_tensor = torch.cat(cond_tensors, dim=-1)
    return weights.linear(cond_tensor)
