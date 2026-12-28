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

"""Differentiable, one-unit-at-a-time Qwen-Image 2.1 backend.

Use the Diffusers reference operators; LightX2V inference kernels with out=
buffers cannot be used to train LoRA factors. No training-framework dependency.
"""

import json
from copy import deepcopy

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from lightx2v.utils.envs import DTYPE_MAP
from tools.extract.reconstruct_lora.fit_unit import LoRALinear, mse

TEMPORAL_LAYERS = (
    "time_text_embed.timestep_embedder.linear_1",
    "time_text_embed.timestep_embedder.linear_2",
    "modulation.1",
    "norm_out.linear",
)


def load_template(source, target):
    """Use the reference model for architecture defaults, layer layout and shapes."""
    from diffusers.models.transformers import transformer_qwenimage21 as ref

    config = json.loads((source.directory / "config.json").read_text())
    if config["_class_name"] != "QwenImage21Transformer2DModel":
        raise ValueError("Only QwenImage21Transformer2DModel is supported")
    with torch.device("meta"):
        model = ref.QwenImage21Transformer2DModel.from_config(config)
    if model.config.patch_size != 1 or not model.config.causal_condition:
        raise ValueError("This backend requires patch_size=1 and causal_condition=true")
    for key, tensor in model.state_dict().items():
        if source.shapes.get(key) != tensor.shape or target.shapes.get(key) != tensor.shape:
            raise ValueError(f"Source/target architecture mismatch: {key}")

    # These frequency tables have no checkpoint entries. Build them on CPU in FP32.
    model.pos_embed = ref.QwenImage21Rope(model.pos_embed.theta, model.pos_embed.axes_dim)
    model.time_text_embed.time_proj = ref.QwenImage21TemporalTimesteps(model.time_text_embed.time_proj.timestep_dim)
    return model


class Unit(nn.Module):
    def __init__(self, kind, model, block_index):
        super().__init__()
        self.kind, self.block_index = kind, block_index
        self.checkpointing = False
        if kind == "temporal":
            self.time_text_embed = model.time_text_embed
            self.modulation = model.modulation
            self.norm_out = model.norm_out
        elif kind == "input":
            self.img_in = model.img_in
            self.txt_in = model.txt_in
        elif kind == "block":
            self.transformer_blocks = nn.ModuleDict({str(block_index): model.transformer_blocks[block_index]})
        elif kind == "output":
            # The temporal unit supplies the final scale.
            self.output_norm = model.norm_out.norm
            self.proj_out = model.proj_out

    def forward(self, record):
        if self.kind == "temporal":
            # The reference time projection computes in FP32, even for BF16 inputs.
            timestep = record["timestep"]
            proj = self.time_text_embed.time_proj(timestep).to(timestep.dtype)
            embedder = self.time_text_embed.timestep_embedder
            first = embedder.linear_1(proj)
            embedding = embedder.linear_2(embedder.act(first))
            return {"first": first, "embedding": embedding, "modulation": self.modulation(embedding), "scale": self.norm_out.linear(self.norm_out.silu(embedding))}
        if self.kind == "input":
            image = self.img_in(record["hidden_states"])
            text = self.txt_in(record["encoder_hidden_states"])
            zeros = text.new_zeros(1, record["target_tokens"] // 4, text.shape[-1])
            x = torch.cat((text, zeros), dim=1).repeat_interleave(record["repeats"], dim=1)
            x[:, record["image_pad_mask"]] = image
            return x
        if self.kind == "block":
            block = self.transformer_blocks[str(self.block_index)]

            def forward(x):
                return block(
                    hidden_states=x,
                    modulation=record["modulation"],
                    rotary_emb=record["rotary_emb"],
                    target_token_mask=record["target_token_mask"],
                    segments=record["segments"],
                    key_valid=record["key_valid"],
                )

            return checkpoint(forward, record["x"], use_reentrant=False) if self.checkpointing and torch.is_grad_enabled() else forward(record["x"])
        # Only denoising-target tokens contribute to the output objective.
        x = record["x"][:, record["target_token_mask"]]
        return self.proj_out(self.output_norm(x) * (1 + record["scale"][:1, None]))

    def loss(self, prediction, record):
        if self.kind == "temporal":
            return sum(mse(prediction[key], record["teacher"][key]) for key in self.loss_outputs)
        mask = None if self.kind == "output" else record["key_valid"]
        return mse(prediction, record["y"], mask)


def build_unit(kind, model, weights, device, dtype, factors=None, active=(), block_index=None):
    # Loading and LoRA injection replace parameters and modules. Copy only this
    # unit's meta structure so both paths can reuse the same unmodified template.
    unit = deepcopy(Unit(kind, model, block_index))
    state = {key: weights[key].to(device=device, dtype=dtype) for key in unit.state_dict()}
    unit.load_state_dict(state, assign=True)
    if kind == "temporal":
        unit.time_text_embed.time_proj.to(device)
    unit.requires_grad_(False)
    if factors is not None:
        for name, module in list(unit.named_modules()):
            if isinstance(module, nn.Linear) and f"{name}.lora_down.weight" in factors:
                replacement = LoRALinear(module, factors[f"{name}.lora_down.weight"], factors[f"{name}.lora_up.weight"], factors[f"{name}.alpha"], name in active)
                parent, _, child = name.rpartition(".")
                setattr(unit.get_submodule(parent), child, replacement)
    return unit.eval()


def update_factors(unit, factors):
    for name, module in unit.named_modules():
        if isinstance(module, LoRALinear) and module.down.requires_grad:
            factors[f"{name}.lora_down.weight"] = module.down.detach().cpu()
            factors[f"{name}.lora_up.weight"] = module.up.detach().cpu()


def move(record, device, dtype):
    return {key: value.to(device=device, dtype=dtype if value.is_floating_point() else value.dtype) if isinstance(value, torch.Tensor) else value for key, value in record.items()}


def prepare_record(raw, model):
    """Expand the native image slots into the reference model's token layout."""
    from diffusers.models.transformers.transformer_qwenimage21 import _qwenimage21_prefix_segments

    mask = raw["img_mask"][0]
    shapes = raw["img_shapes"]
    repeats = torch.where(mask, 4, 1)
    expanded = mask.repeat_interleave(repeats)
    ids, target_mask = model.build_token_metadata(expanded, shapes)
    valid = torch.ones(1, expanded.numel(), dtype=torch.bool)
    text_valid = raw["encoder_hidden_states_mask"]
    if text_valid is not None:
        text_length = raw["encoder_hidden_states"].shape[1]
        valid[:, ~expanded] = text_valid.bool()[:, ~mask[:text_length]]
    return {
        "hidden_states": raw["hidden_states"],
        "encoder_hidden_states": raw["encoder_hidden_states"],
        "timestep": raw["timestep"],
        "repeats": repeats,
        "image_pad_mask": expanded,
        "target_tokens": shapes[-1][1] * shapes[-1][2],
        "target_token_mask": target_mask,
        "key_valid": valid,
        "rotary_emb": model.pos_embed(shapes, expanded, device=torch.device("cpu")),
        "segments": _qwenimage21_prefix_segments(ids, int((~target_mask).sum())),
    }


def trace_records(trace, compute_dtype):
    """Read a single-request trace and preserve the native timestep rounding."""
    if trace["format_version"] != 1:
        raise ValueError("Expected native validation trace format_version=1")
    condition = trace["condition"]
    text = condition["prompt_embed"]
    prefix = condition["image_pad_mask"]
    if text.shape[0] != 1 or prefix.shape != text.shape[:2]:
        raise ValueError("Expected one prompt with a matching image mask per trace")
    source = condition.get("source_latents")
    shapes = [*condition["source_img_shapes"], (1, trace["height"] // 16, trace["width"] // 16)]
    target_tokens = shapes[-1][1] * shapes[-1][2]
    mask = torch.cat((prefix, torch.ones(1, target_tokens // 4, dtype=torch.bool)), dim=1)

    # The native model casts to the collection dtype before dividing by 1000.
    timesteps = (trace["timesteps"].to(DTYPE_MAP[trace["collection_dtype"]]) / 1000).to(compute_dtype)
    if not trace["steps"] or len(trace["steps"]) != len(timesteps):
        raise ValueError("Incomplete calibration trace")
    if not ((timesteps >= 0) & (timesteps <= 1)).all():
        raise ValueError("Expected normalized calibration timesteps in [0, 1]")
    for index, step in enumerate(trace["steps"]):
        if step["step_index"] != index:
            raise ValueError("Unexpected denoising step order")
        latents = step["latents"]
        if latents.shape[:2] != (1, target_tokens):
            raise ValueError("Trace canvas and latent shape disagree")
        yield {
            "hidden_states": torch.cat((source, latents), dim=1) if source is not None else latents,
            "encoder_hidden_states": text,
            "encoder_hidden_states_mask": condition.get("prompt_embed_mask"),
            "img_mask": mask,
            "img_shapes": shapes,
            "timestep": timesteps[index].reshape(1),
        }
