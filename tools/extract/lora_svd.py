# Copyright 2026 The LightX2V Team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Select matching Linear modules and factor their weight deltas."""

import fnmatch
import math
import os
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file


def select_layers(modules, patterns):
    """Match every pattern against the caller's candidate module names."""
    selected = set()
    for pattern in patterns:
        matches = {name for name in modules if fnmatch.fnmatchcase(name, pattern)}
        if not matches:
            raise ValueError(f"Layer pattern matches no Linear weights: {pattern}")
        selected.update(matches)
    return sorted(selected)


def check_rank_alpha(rank, alpha):
    if rank < 1 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Rank and alpha must be positive and finite")


def check_output(output):
    if output.suffix != ".safetensors" or os.path.lexists(output):
        raise ValueError(f"Choose a new .safetensors file: {output}")


def decompose(delta, rank, alpha):
    """Return up, down such that (alpha / effective rank) * up @ down approximates delta."""
    rank = min(rank, *delta.shape)
    u, s, vh = torch.linalg.svd(delta.float(), full_matrices=False)
    root = (s[:rank] * (rank / alpha)).sqrt()
    return u[:, :rank] * root, root[:, None] * vh[:rank]


def layer_factors(name, up, down, alpha):
    return {
        f"{name}.lora_up.weight": up.cpu().contiguous(),
        f"{name}.lora_down.weight": down.cpu().contiguous(),
        f"{name}.alpha": torch.tensor(alpha, dtype=torch.float32),
    }


def extract_layer(source, target, name, rank, alpha, device):
    key = f"{name}.weight"
    base, tuned = source[key], target[key]
    if not base.is_floating_point() or not tuned.is_floating_point():
        raise ValueError(f"Expected floating-point weights: {key}")
    delta = tuned.float() - base.float()
    if not torch.isfinite(delta).all():
        raise ValueError(f"Non-finite delta: {key}")
    if not torch.count_nonzero(delta):
        return {}
    up, down = decompose(delta.to(device), rank, alpha)
    return layer_factors(name, up, down, alpha)


def save_adapter(output, factors, dtype):
    """Publish a complete new adapter, keeping scaling scalars in FP32."""
    weights = {}
    for name, value in factors.items():
        tensor = value.to(torch.float32 if name.endswith(".alpha") else dtype)
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite LoRA weight: {name}. Check alpha and output precision")
        weights[name] = tensor
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        path = Path(folder) / output.name
        save_file(weights, path, metadata={"format": "pt"})
        os.link(path, output)
    print(f"Saved {len(weights) // 3} LoRA pairs to {output}", flush=True)
    return weights
