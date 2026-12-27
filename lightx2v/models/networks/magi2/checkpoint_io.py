# SPDX-License-Identifier: Apache-2.0
"""Safetensors inspection, arch resolution, and per-unit EP streaming loader for MAGI-2."""

from __future__ import annotations

import json
import mmap
import os
import re
import threading
import time
from collections import defaultdict
from collections.abc import MutableMapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from typing import Any, Iterator

import safetensors.torch
import torch
import torch.distributed as dist
from loguru import logger
from safetensors import safe_open

from lightx2v.common.offload.resident import uniform_resident_indices
from lightx2v.common.offload.shared_weight_map import SharedWeightViewMap
from lightx2v.models.networks.magi2.arch_config import (
    Magi2ArchConfig,
    Magi2PreviewArchConfig,
    Magi2RefinerArchConfig,
)

_INDEX_NAME = "model.safetensors.index.json"
_SINGLE_NAME = "model.safetensors"

_LAYER_KEY_RE = re.compile(r"^block\.layers\.(\d+)\.(.+)$")

# Preview key regexes
_CKPT_W_GATE = "W_gate"
_CKPT_W_UP = "W_up"
_CKPT_W_DOWN = "W_down"
_RAW_EXPERT_BIAS_RE = re.compile(r"^block\.layers\.(\d+)\.mlp\.moe_mlp\.router\.expert_bias$")
_EMA_EXPERT_BIAS_RE = re.compile(r"^block\.layers\.(\d+)\.mlp\.moe_mlp\.router\.expert_bias_ema$")
_MHC_PHI_RE = re.compile(r"^(.*)\.mhc_phi_fused_(attn|mlp)$")
_MHC_PARAM_RE = re.compile(r"^(.*)\.mhc_(alpha|bias)_(pre|post|res)_(attn|mlp)$")
_SINKS_RE = re.compile(r"^(.*)\.attention\.sinks$")
_MOE_GATE_RE = re.compile(r"^(.*)\.moe_mlp\.gate$")

_PREVIEW_EP_SHARD_SUFFIXES = (
    "moe_mlp.router.gate",
    "moe_mlp.router.expert_bias",
    f"moe_mlp.{_CKPT_W_GATE}",
    f"moe_mlp.{_CKPT_W_UP}",
    f"moe_mlp.{_CKPT_W_DOWN}",
)

_OFFICIAL_EP_SHARD_SUFFIXES = (
    "moe_mlp.router.gate",
    "moe_mlp.router.expert_bias",
    "moe_mlp.experts.w13_weight",
    "moe_mlp.experts.w2",
)


@dataclass(frozen=True)
class Magi2ExpertShard:
    """Head-major 1D EP slice specification for MAGI-2 MoE layers."""

    ep_size: int
    ep_rank: int
    num_heads: int
    num_experts: int

    @property
    def local_num_heads(self) -> int:
        return self.num_heads // self.ep_size

    @classmethod
    def from_group(
        cls,
        *,
        ep_group: dist.ProcessGroup | None,
        num_heads: int,
        num_experts: int,
    ) -> Magi2ExpertShard:
        ep_size = 1 if ep_group is None else dist.get_world_size(ep_group)
        ep_rank = 0 if ep_group is None else dist.get_rank(ep_group)
        if num_heads % ep_size != 0:
            raise ValueError(f"MAGI-2 expert parallelism requires ep_size ({ep_size}) to divide moe_num_heads ({num_heads})")
        return cls(ep_size=ep_size, ep_rank=ep_rank, num_heads=num_heads, num_experts=num_experts)

    @property
    def row_range(self) -> tuple[int, int] | None:
        if self.ep_size == 1:
            return None
        rows = self.local_num_heads * self.num_experts
        return self.ep_rank * rows, (self.ep_rank + 1) * rows


class _UnpinnedCPUWeightMap(SharedWeightViewMap, MutableMapping):
    """Mapping passed to WeightModule.load() when pin_cpu_weights=False to avoid pinning CPU tensors."""

    def __init__(self, data: dict[str, torch.Tensor]) -> None:
        self._data = data
        # consume_weight() calls take() before is_shared() (arguments evaluate left to right), so the
        # sharedness of a consumed key must survive the pop; otherwise every consumed CPU tensor reads
        # as private and the loader pins a fresh copy of it.
        self._taken_shared: dict[str, bool] = {}

    def is_shared(self, key: str) -> bool:
        if key in self._data:
            return self._data[key].device.type == "cpu"
        return self._taken_shared.get(key, False)

    def take(self, key: str) -> torch.Tensor:
        tensor = self._data.pop(key)
        self._taken_shared[key] = tensor.device.type == "cpu"
        return tensor

    def pop(self, key: str, *default) -> torch.Tensor:
        return self._data.pop(key, *default)

    def get(self, key: str, default=None):
        return self._data.get(key, default)

    def keys(self):
        return self._data.keys()

    def items(self):
        return self._data.items()

    def __getitem__(self, key: str) -> torch.Tensor:
        return self._data[key]

    def __setitem__(self, key: str, value: torch.Tensor) -> None:
        self._data[key] = value

    def __delitem__(self, key: str) -> None:
        del self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def clear(self) -> None:
        self._data.clear()
        self._taken_shared.clear()


# ---------------------------------------------------------------------------
# Safetensors header utilities
# ---------------------------------------------------------------------------


def read_weight_map(checkpoint_dir: str) -> dict[str, str]:
    index_path = os.path.join(checkpoint_dir, _INDEX_NAME)
    if os.path.exists(index_path):
        with open(index_path, encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        return {name: os.path.join(checkpoint_dir, shard) for name, shard in weight_map.items()}

    single_path = os.path.join(checkpoint_dir, _SINGLE_NAME)
    if not os.path.exists(single_path):
        raise FileNotFoundError(f"No {_INDEX_NAME} or {_SINGLE_NAME} found under {checkpoint_dir}")
    with safe_open(single_path, framework="pt") as handle:
        return {name: single_path for name in handle.keys()}


_CHECKPOINT_SHAPES_CACHE: dict[tuple[str, float], dict[str, tuple[int, ...]]] = {}


def _read_safetensors_header_shapes(path: str) -> dict[str, tuple[int, ...]]:
    """Read only the JSON header prefix of a safetensors file without mmapping the payload."""
    import struct

    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    return {k: tuple(v["shape"]) for k, v in header.items() if k != "__metadata__" and isinstance(v, dict) and "shape" in v}


def checkpoint_shapes(checkpoint_dir: str) -> dict[str, tuple[int, ...]]:
    """Read tensor shapes from safetensors headers without mmapping tensor payloads (cached per dir mtime)."""
    abs_dir = os.path.abspath(checkpoint_dir)
    index_path = os.path.join(abs_dir, _INDEX_NAME)
    sentinel = index_path if os.path.exists(index_path) else os.path.join(abs_dir, _SINGLE_NAME)
    try:
        mtime = os.path.getmtime(sentinel)
    except OSError:
        mtime = 0.0
    cache_key = (abs_dir, mtime)
    cached = _CHECKPOINT_SHAPES_CACHE.get(cache_key)
    if cached is not None:
        return dict(cached)

    files = sorted(set(read_weight_map(checkpoint_dir).values()))
    shapes: dict[str, tuple[int, ...]] = {}
    if len(files) == 1:
        shapes.update(_read_safetensors_header_shapes(files[0]))
    else:
        with ThreadPoolExecutor(max_workers=min(16, len(files))) as pool:
            for part in pool.map(_read_safetensors_header_shapes, files):
                shapes.update(part)
    _CHECKPOINT_SHAPES_CACHE[cache_key] = shapes
    return dict(shapes)


def _as_tuple(value: Any) -> Any:
    return tuple(value) if isinstance(value, (list, tuple)) else value


# ---------------------------------------------------------------------------
# Official MAGI-2 arch inference & key mapping
# ---------------------------------------------------------------------------


def infer_magi2_official_arch(shapes: dict[str, tuple[int, ...]]) -> dict[str, Any]:
    """Infer official MAGI-2 architecture hyperparameters directly from safetensors header shapes."""
    layers: dict[int, dict[str, tuple[int, ...]]] = defaultdict(dict)
    for name, shape in shapes.items():
        m = _LAYER_KEY_RE.match(name)
        if m:
            layers[int(m.group(1))][m.group(2)] = shape
    if not layers:
        raise ValueError("Official MAGI-2 checkpoint has no block.layers.* tensors")

    hidden = layers[0]["attention.linear_qkv.weight"][1]
    widths = {i: t["attention.pre_norm.weight"][0] for i, t in layers.items()}
    mm_layers = tuple(sorted(i for i, w in widths.items() if w != hidden))
    moe_layers = tuple(sorted(i for i, t in layers.items() if "mlp.moe_mlp.W_gate_up" in t))
    plain_idx = next((i for i in sorted(layers) if i not in mm_layers), 0)
    plain = layers[plain_idx]
    head_dim = plain["attention.q_norm.weight"][0]
    heads = plain["attention.linear_g.weight"][0]
    num_modality = max(widths.values()) // hidden
    residual_stream_dim = shapes["pre_adapter.video_embedder.weight"][0]

    arch: dict[str, Any] = {
        "num_layers": len(layers),
        "hidden_size": hidden,
        "head_dim": head_dim,
        "num_attention_heads": heads,
        "num_query_groups": (plain["attention.linear_qkv.weight"][0] // head_dim - heads) // 2,
        "mm_layers": mm_layers,
        "moe_layers": moe_layers,
        "num_modality": num_modality,
        "num_stream": residual_stream_dim // hidden,
        "video_in_channels": shapes["pre_adapter.video_embedder.weight"][1],
        "audio_in_channels": shapes["pre_adapter.audio_embedder.weight"][1],
        "text_in_channels": shapes["pre_adapter.text_embedder.weight"][1],
    }
    dense_layer = next((t for t in layers.values() if "mlp.down_proj.weight" in t), None)
    if dense_layer is not None:
        arch["dense_intermediate_size"] = dense_layer["mlp.down_proj.weight"][1]

    if moe_layers:
        moe = layers[moe_layers[0]]
        total_experts, two_inter, _ = moe["mlp.moe_mlp.W_gate_up"]
        moe_head_dim = moe["mlp.moe_mlp.W_down"][1]
        split_merge_dim = moe["mlp.split_linear.weight"][0]
        moe_heads = split_merge_dim // moe_head_dim
        arch.update(
            split_merge_intermediate_size=split_merge_dim if split_merge_dim != hidden else None,
            moe_num_heads=moe_heads,
            moe_num_experts=total_experts // moe_heads,
            moe_expert_intermediate_size=two_inter // 2,
            moe_shared_expert_intermediate_size=moe["mlp.shared_gate_up_proj.weight"][0] // 2,
            moe_modality_expert_intermediate_size=moe["mlp.modality_gate_up_proj.weight"][0] // (2 * num_modality),
        )
    return arch


def resolve_magi2_arch_config(checkpoint_dir: str, config: dict | None = None) -> Magi2ArchConfig:
    """Resolve Magi2ArchConfig from checkpoint shapes and optional JSON/config overrides."""
    inferred = infer_magi2_official_arch(checkpoint_shapes(checkpoint_dir))
    valid_fields = {f.name for f in fields(Magi2ArchConfig)}
    kwargs: dict[str, Any] = {k: v for k, v in inferred.items() if k in valid_fields}

    arch_json = (config or {}).get("arch_json")
    if arch_json and os.path.isfile(arch_json):
        with open(arch_json, encoding="utf-8") as f:
            meta = json.load(f)
        arch_meta = meta.get("arch_config") or {}
        if "use_multimodal_rope" in arch_meta:
            kwargs["use_multimodal_rope"] = bool(arch_meta["use_multimodal_rope"])
        moe_meta = arch_meta.get("moe_config") or {}
        if "top_k" in moe_meta:
            kwargs["moe_top_k"] = int(moe_meta["top_k"])
        if "route_scale" in moe_meta:
            kwargs["moe_route_scale"] = float(moe_meta["route_scale"])

    overrides = (config or {}).get("arch_overrides") or {}
    for k, v in overrides.items():
        if k in valid_fields:
            kwargs[k] = tuple(v) if k in ("mm_layers", "moe_layers", "vae_stride") and isinstance(v, list) else v

    return Magi2ArchConfig(**kwargs)


def check_magi2_official_arch(arch_config: Magi2ArchConfig, checkpoint_dir: str) -> None:
    inferred = infer_magi2_official_arch(checkpoint_shapes(checkpoint_dir))
    mismatched = [
        f"{field}: config {getattr(arch_config, field)!r}, checkpoint {value!r}"
        for field, value in inferred.items()
        if hasattr(arch_config, field) and _as_tuple(getattr(arch_config, field)) != _as_tuple(value)
    ]
    if mismatched:
        raise ValueError(f"Magi2ArchConfig mismatches checkpoint {checkpoint_dir}:\n  " + "\n  ".join(mismatched))


def map_official_key(source_name: str) -> str:
    if source_name.endswith("_scale"):
        return map_official_key(source_name.removesuffix("_scale")) + "_scale"
    name = source_name
    if name.startswith("block.layers."):
        name = "blocks." + name[len("block.layers.") :]
    if name.endswith(".attention.sinks"):
        return name[: -len(".attention.sinks")] + ".attention.attn.sinks"
    if name.endswith(".mlp.gate_up_proj.weight"):
        return name[: -len(".mlp.gate_up_proj.weight")] + ".mlp.up_gate_proj.weight"
    if name.endswith(".mlp.shared_gate_up_proj.weight"):
        return name[: -len(".mlp.shared_gate_up_proj.weight")] + ".mlp.shared_expert_fc1.weight"
    if name.endswith(".mlp.shared_down_proj.weight"):
        return name[: -len(".mlp.shared_down_proj.weight")] + ".mlp.shared_expert_fc2.weight"
    if name.endswith(".mlp.modality_gate_up_proj.weight"):
        return name[: -len(".mlp.modality_gate_up_proj.weight")] + ".mlp.modality_specific_shared_expert_fc1.weight"
    if name.endswith(".mlp.modality_down_proj.weight"):
        return name[: -len(".mlp.modality_down_proj.weight")] + ".mlp.modality_specific_shared_expert_fc2.weight"
    if name.endswith(".moe_mlp.router.weight"):
        return name[: -len(".moe_mlp.router.weight")] + ".moe_mlp.router.gate"
    if name.endswith(".moe_mlp.W_gate_up"):
        return name[: -len(".moe_mlp.W_gate_up")] + ".moe_mlp.experts.w13_weight"
    if name.endswith(".moe_mlp.W_down"):
        return name[: -len(".moe_mlp.W_down")] + ".moe_mlp.experts.w2"
    return name


def is_official_fp32_key(name: str) -> bool:
    return (
        name.startswith(("pre_adapter.", "post_adapter."))
        or ".mhc_" in name
        or name.endswith(
            (
                ".pre_norm.weight",
                ".q_norm.weight",
                ".k_norm.weight",
                ".linear_g.weight",
                ".router.gate",
                ".router.expert_bias",
                ".sinks",
            )
        )
    )


# ---------------------------------------------------------------------------
# Legacy MAGI-2-preview / Refiner arch inference & key mapping
# ---------------------------------------------------------------------------


def infer_magi2_preview_arch(shapes: dict[str, tuple[int, ...]]) -> dict[str, Any]:
    """Infer Preview/Refiner architecture hyperparameters from safetensors shapes."""
    layers: dict[int, dict[str, tuple[int, ...]]] = defaultdict(dict)
    for name, shape in shapes.items():
        m = _LAYER_KEY_RE.match(name)
        if m:
            layers[int(m.group(1))][m.group(2)] = shape
    if not layers:
        raise ValueError("MAGI-2 Preview/Refiner checkpoint has no block.layers.* tensors")

    hidden = layers[0]["attention.linear_qkv.weight"][1]
    widths = {i: t["attention.pre_norm.weight"][0] for i, t in layers.items()}
    mm_layers = tuple(sorted(i for i, w in widths.items() if w != hidden))
    plain = layers[next(i for i in sorted(layers) if i not in mm_layers)]
    head_dim = plain["attention.q_norm.weight"][0]
    heads = plain["attention.linear_g.weight"][0]
    arch: dict[str, Any] = {
        "num_layers": len(layers),
        "hidden_size": hidden,
        "head_dim": head_dim,
        "num_attention_heads": heads,
        "num_query_groups": (plain["attention.linear_qkv.weight"][0] // head_dim - heads) // 2,
        "mm_layers": mm_layers,
        "num_modality": max(widths.values()) // hidden,
        "residual_stream_dim": shapes["pre_adapter.video_embedder.weight"][0],
        "rope_bands": shapes["pre_adapter.rope.bands"][0],
        "rotary_dim": 6 * shapes["pre_adapter.rope.bands"][0],
        "video_in_channels": shapes["pre_adapter.video_embedder.weight"][1],
        "audio_in_channels": shapes["pre_adapter.audio_embedder.weight"][1],
        "text_in_channels": shapes["pre_adapter.text_embedder.weight"][1],
    }
    if "attention.sinks" in plain:
        arch["sink_token_num"] = plain["attention.sinks"][0]
    if "mhc_bias_pre_attn" in plain:
        arch["num_stream"] = plain["mhc_bias_pre_attn"][0]
    if mm_layers:
        dense = layers[mm_layers[0]]["mlp.down_proj.weight"][1]
        arch["dense_intermediate_size"] = dense
        arch["ffn_hidden_size"] = dense
    elif "mlp.down_proj.weight" in plain:
        arch["ffn_hidden_size"] = plain["mlp.down_proj.weight"][1]

    moe = next((t for t in layers.values() if "mlp.moe_mlp.W_gate" in t), None)
    if moe is not None:
        total, moe_head_dim, inter = moe["mlp.moe_mlp.W_gate"]
        split_merge_dim = moe["mlp.split_linear.weight"][0]
        moe_heads = split_merge_dim // moe_head_dim
        arch.update(
            split_merge_intermediate_size=split_merge_dim if split_merge_dim != hidden else None,
            moe_num_heads=moe_heads,
            moe_num_experts=total // moe_heads,
            moe_expert_intermediate_size=inter,
            moe_shared_expert_intermediate_size=moe["mlp.shared_expert_fc1.weight"][0] // 2,
            moe_modality_expert_intermediate_size=moe["mlp.modality_specific_shared_expert_fc1.weight"][0] // (2 * arch["num_modality"]),
        )
    return arch


def load_magi2_resized_meta(checkpoint_dir: str, config: dict | None = None) -> dict[str, Any]:
    candidates: list[str] = []
    if config and config.get("arch_json"):
        candidates.append(str(config["arch_json"]))
    candidates.append(os.path.join(os.path.dirname(os.path.abspath(checkpoint_dir)), "magi2_preview_resized.json"))
    for path in candidates:
        if path and os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
    return {}


def resolve_preview_arch_config(checkpoint_dir: str, config: dict | None = None) -> Magi2PreviewArchConfig:
    inferred = infer_magi2_preview_arch(checkpoint_shapes(checkpoint_dir))
    valid_fields = {f.name for f in fields(Magi2PreviewArchConfig)}
    kwargs: dict[str, Any] = {k: v for k, v in inferred.items() if k in valid_fields}

    meta = load_magi2_resized_meta(checkpoint_dir, config)
    arch_meta = meta.get("arch_config") or {}
    moe_meta = arch_meta.get("moe_config") or {}
    if "top_k" in moe_meta:
        kwargs["moe_top_k"] = int(moe_meta["top_k"])
    if "route_scale" in moe_meta:
        kwargs["moe_route_scale"] = float(moe_meta["route_scale"])
    if "score_func" in moe_meta:
        kwargs["moe_score_func"] = str(moe_meta["score_func"])
    if "route_norm" in moe_meta:
        kwargs["moe_route_norm"] = bool(moe_meta["route_norm"])

    mhc_meta = arch_meta.get("mhc_config") or {}
    if "alpha_init" in mhc_meta:
        kwargs["mhc_alpha_init"] = float(mhc_meta["alpha_init"])

    if not moe_meta and inferred.get("hidden_size") == 6144 and inferred.get("moe_num_heads") == 16:
        kwargs.setdefault("moe_top_k", 8)
        kwargs.setdefault("moe_route_scale", 5.16)

    overrides = (config or {}).get("arch_overrides") or {}
    for k, v in overrides.items():
        if k in valid_fields:
            kwargs[k] = tuple(v) if k in ("mm_layers", "vae_stride") and isinstance(v, list) else v

    return Magi2PreviewArchConfig(**kwargs)


def check_magi2_preview_arch(arch_config: Magi2PreviewArchConfig | Magi2RefinerArchConfig, checkpoint_dir: str) -> None:
    inferred = infer_magi2_preview_arch(checkpoint_shapes(checkpoint_dir))
    mismatched = [
        f"{field}: config {getattr(arch_config, field)!r}, checkpoint {value!r}"
        for field, value in inferred.items()
        if hasattr(arch_config, field) and _as_tuple(getattr(arch_config, field)) != _as_tuple(value)
    ]
    if mismatched:
        raise ValueError(f"{type(arch_config).__name__} mismatches checkpoint {checkpoint_dir}:\n  " + "\n  ".join(mismatched))


def map_preview_key(source_name: str) -> str | None:
    if _RAW_EXPERT_BIAS_RE.match(source_name):
        return None
    name = _EMA_EXPERT_BIAS_RE.sub(r"blocks.\1.mlp.moe_mlp.router.expert_bias", source_name)
    if name.startswith("block.layers."):
        name = "blocks." + name[len("block.layers.") :]
    name = _MHC_PHI_RE.sub(r"\1.mhc_\2.phi_fused", name)
    name = _MHC_PARAM_RE.sub(r"\1.mhc_\4.\2_\3", name)
    name = _SINKS_RE.sub(r"\1.attention.attn.sinks", name)
    name = _MOE_GATE_RE.sub(r"\1.moe_mlp.router.gate", name)
    return name


def map_refiner_key(source_name: str) -> str | None:
    if source_name.startswith("block.layers."):
        return "blocks." + source_name[len("block.layers.") :]
    return source_name


def is_preview_fp32_key(name: str) -> bool:
    return (
        name.startswith(("pre_adapter.", "post_adapter."))
        or ".mhc_" in name
        or name.endswith(
            (
                ".mhc_norm.weight",
                ".pre_norm.weight",
                ".q_norm.weight",
                ".k_norm.weight",
                ".router.gate",
                ".router.expert_bias",
                ".sinks",
            )
        )
    )


def is_preview_rms_norm_key(name: str) -> bool:
    return name.endswith(
        (
            ".final_norm_video.weight",
            ".final_norm_audio.weight",
            ".mhc_norm.weight",
            ".pre_norm.weight",
            ".q_norm.weight",
            ".k_norm.weight",
        )
    )


# ---------------------------------------------------------------------------
# Tensor transforms & per-unit streaming loader
# ---------------------------------------------------------------------------


def _interleave_grouped_gate_up(w: torch.Tensor, *, num_modality: int) -> torch.Tensor:
    total_out, in_dim = w.shape
    inter = total_out // (2 * num_modality)
    return w.view(num_modality, 2, inter, in_dim).transpose(1, 2).reshape(total_out, in_dim).contiguous()


def _interleave_expert_gate_up(w: torch.Tensor) -> torch.Tensor:
    le, two_inter, d = w.shape
    inter = two_inter // 2
    return w.view(le, 2, inter, d).transpose(1, 2).reshape(le, two_inter, d).contiguous()


def _fuse_preview_w13(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    experts, _, intermediate = gate.shape
    return torch.stack((gate.transpose(1, 2), up.transpose(1, 2)), dim=2).reshape(experts, 2 * intermediate, -1).contiguous()


def _relayout_preview_experts(raw: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    gate_suffix = f".moe_mlp.{_CKPT_W_GATE}"
    up_suffix = f".moe_mlp.{_CKPT_W_UP}"
    down_suffix = f".moe_mlp.{_CKPT_W_DOWN}"
    for name in list(raw.keys()):
        if name not in raw:
            continue
        tensor = raw.pop(name)
        if name.endswith(gate_suffix):
            prefix = name[: -len(gate_suffix)]
            up_tensor = raw.pop(f"{prefix}{up_suffix}")
            state[f"{prefix}.moe_mlp.experts.w13_weight"] = _fuse_preview_w13(tensor, up_tensor)
        elif name.endswith(up_suffix):
            prefix = name[: -len(up_suffix)]
            gate_tensor = raw.pop(f"{prefix}{gate_suffix}")
            state[f"{prefix}.moe_mlp.experts.w13_weight"] = _fuse_preview_w13(gate_tensor, tensor)
        elif name.endswith(down_suffix):
            prefix = name[: -len(down_suffix)]
            state[f"{prefix}.moe_mlp.experts.w2"] = tensor.transpose(1, 2).contiguous()
        else:
            state[name] = tensor
    return state


def unit_key(target_name: str) -> str:
    if target_name.startswith("blocks."):
        parts = target_name.split(".", 2)
        return f"{parts[0]}.{parts[1]}"
    return target_name.split(".", 1)[0]


def unit_sort_key(unit: str) -> tuple[int, int, str]:
    if unit == "pre_adapter":
        return (0, 0, unit)
    if unit.startswith("blocks."):
        return (1, int(unit.split(".", 1)[1]), unit)
    if unit == "post_adapter":
        return (2, 0, unit)
    return (3, 0, unit)


def _read_rows(handle, name: str, *, row_range: tuple[int, int] | None) -> torch.Tensor:
    if row_range is None:
        return handle.get_tensor(name)
    view = handle.get_slice(name)
    total_rows = view.get_shape()[0]
    start, end = row_range
    if end > total_rows:
        raise ValueError(f"{name}: expert shard rows [{start}, {end}) exceed {total_rows}; ep_size mismatches checkpoint")
    return view[start:end]


_MUSART = None


def _load_musart():
    global _MUSART
    if _MUSART is None:
        import ctypes

        _MUSART = ctypes.CDLL("libmusart.so")
    return _MUSART


def _musa_host_register(ptr: int, nbytes: int) -> bool:
    """Page-lock host memory in place via the public MUSA runtime; False where unavailable."""
    try:
        import ctypes

        lib = _load_musart()
        err = lib.musaHostRegister(ctypes.c_void_p(ptr), ctypes.c_size_t(nbytes), 0)
        if err != 0:
            lib.musaGetLastError()
            return False
        return True
    except OSError:
        return False


def _musa_host_unregister(ptr: int) -> None:
    """Release a prior ``musaHostRegister`` lock before unmapping the backing pages."""
    if not ptr:
        return
    try:
        import ctypes

        lib = _load_musart()
        err = lib.musaHostUnregister(ctypes.c_void_p(ptr))
        if err != 0:
            lib.musaGetLastError()
    except OSError:
        pass


class _PinnedAnonymousMmap(mmap.mmap):
    """Anonymous mmap that unregisters its MUSA page lock when the last tensor view is freed."""

    _registered_ptr: int = 0

    def __del__(self) -> None:
        ptr = self._registered_ptr
        if ptr:
            self._registered_ptr = 0
            _musa_host_unregister(ptr)


def _parallel_copy_(dst: torch.Tensor, src: torch.Tensor, pool: ThreadPoolExecutor | None = None) -> None:
    """Copy `src` into `dst`, splitting dim 0 across `pool` for large CPU tensors under OMP_NUM_THREADS=1."""
    if pool is None or dst.device.type != "cpu" or dst.dim() < 1 or dst.shape[0] < 4 or dst.numel() * dst.element_size() < (32 << 20):
        dst.copy_(src)
        return
    workers = min(getattr(pool, "_max_workers", 4), dst.shape[0])
    if workers <= 1:
        dst.copy_(src)
        return
    step = (dst.shape[0] + workers - 1) // workers
    ranges = [(s, min(s + step, dst.shape[0])) for s in range(0, dst.shape[0], step)]

    def _copy_slice(r: tuple[int, int]) -> None:
        s, e = r
        dst[s:e].copy_(src[s:e])

    list(pool.map(_copy_slice, ranges))


def _pinned_exact(tensor: torch.Tensor, *, pool: ThreadPoolExecutor | None = None) -> torch.Tensor:
    """An exact-size page-locked copy of a CPU tensor.

    ``torch.empty(pin_memory=True)`` draws from the pinned host cache, which rounds blocks up to
    powers of two: on a ~900 GiB bf16 checkpoint that rounding alone wastes ~80 GiB. Here the
    buffer is an anonymous mmap of exactly the tensor's bytes (whole pages), page-locked in place
    and unregistered automatically when the tensor storage is reclaimed.
    """
    nbytes = tensor.numel() * tensor.element_size()
    if nbytes == 0:
        return tensor
    m = _PinnedAnonymousMmap(-1, nbytes, flags=mmap.MAP_PRIVATE)
    flat = torch.frombuffer(m, dtype=torch.uint8)
    ptr = flat.data_ptr()
    if not _musa_host_register(ptr, nbytes):
        del flat, m
        try:
            out = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
        except RuntimeError:
            # Driver pinned-total ceiling (~750 GiB on this node): keep the tensor pageable;
            # the H2D path bounces it through a reusable buffer with a blocking copy.
            logger.warning(f"[magi2] pinned ceiling hit; keeping a {nbytes / 2**30:.2f} GiB tensor pageable")
            out = torch.empty(tensor.shape, dtype=tensor.dtype)
        _parallel_copy_(out, tensor, pool)
        return out
    m._registered_ptr = ptr
    out = flat.view(tensor.dtype).view(tensor.shape)
    _parallel_copy_(out, tensor, pool)
    out._magi2_pin_mapping = m  # keep the mapping (and its lock) alive with the tensor
    return out


def _pinned_exact_interleave_expert(tensor: torch.Tensor, *, dtype: torch.dtype, pool: ThreadPoolExecutor | None = None) -> torch.Tensor:
    """Fuse expert w13 gate/up interleaving directly into an exact-size page-locked buffer (one pass, zero intermediate copy)."""
    le, two_inter, d = tensor.shape
    inter = two_inter // 2
    src_view = tensor.view(le, 2, inter, d).transpose(1, 2)
    nbytes = tensor.numel() * torch.empty((), dtype=dtype).element_size()
    if nbytes == 0:
        return tensor.to(dtype=dtype)
    m = _PinnedAnonymousMmap(-1, nbytes, flags=mmap.MAP_PRIVATE)
    flat = torch.frombuffer(m, dtype=torch.uint8)
    ptr = flat.data_ptr()
    if not _musa_host_register(ptr, nbytes):
        del flat, m
        try:
            out = torch.empty((le, two_inter, d), dtype=dtype, pin_memory=True)
        except RuntimeError:
            logger.warning(f"[magi2] pinned ceiling hit; keeping a {nbytes / 2**30:.2f} GiB tensor pageable")
            out = torch.empty((le, two_inter, d), dtype=dtype)
        _parallel_copy_(out.view(le, inter, 2, d), src_view, pool)
        return out
    m._registered_ptr = ptr
    out = flat.view(dtype).view(le, two_inter, d)
    _parallel_copy_(out.view(le, inter, 2, d), src_view, pool)
    out._magi2_pin_mapping = m
    return out


# Zero-copy alternative to safe_open reads: one shared mapping per shard file, tensors and expert row
# slices are views into it. Used when pin_cpu=False, so every rank reads the same page cache instead of
# materializing its own CPU copy (safe_open's get_tensor / get_slice both allocate).
_MMAP_FILES: dict[str, dict[str, torch.Tensor]] = {}
_MMAP_LOCK = threading.Lock()


def clear_magi2_mmap_cache() -> None:
    """Drop cached safetensors mmap views so unloaded checkpoints release file mappings."""
    with _MMAP_LOCK:
        _MMAP_FILES.clear()


def release_host_memory() -> None:
    """Reclaim Python objects and return freed glibc heap arenas to the OS (best-effort)."""
    import ctypes
    import gc

    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def _mmap_views(path: str) -> dict[str, torch.Tensor]:
    with _MMAP_LOCK:
        views = _MMAP_FILES.get(path)
        if views is None:
            views = _MMAP_FILES[path] = safetensors.torch.load_file(path, device="cpu")
        return views


def _read_rows_mmap(path: str, name: str, *, row_range: tuple[int, int] | None) -> torch.Tensor:
    tensor = _mmap_views(path)[name]
    if row_range is None:
        return tensor
    start, end = row_range
    if end > tensor.shape[0]:
        raise ValueError(f"{name}: expert shard rows [{start}, {end}) exceed {tensor.shape[0]}; ep_size mismatches checkpoint")
    return tensor[start:end]


def stream_magi2_units(
    *,
    checkpoint_dir: str,
    mode: str,
    arch_config: Magi2ArchConfig | Magi2PreviewArchConfig | Magi2RefinerArchConfig,
    shard: Magi2ExpertShard,
    param_dtype: torch.dtype,
    device: torch.device,
    resident_block_indices: frozenset[int] | None,
    adapters_on_device: bool | None,
    pin_cpu: bool = True,
    pin_expert_down_blocks: int = 0,
    max_workers: int = 8,
    hybrid_host_offload: bool = False,
    fp8_blockwise: bool = False,
    biren_w8a16_moe: bool = False,
) -> Iterator[tuple[str, dict[str, torch.Tensor] | _UnpinnedCPUWeightMap]]:
    """Stream checkpoint unit-by-unit (pre_adapter, blocks.0..N-1, post_adapter) for WeightModule.load()."""
    if mode == "official":
        key_fn = map_official_key
        is_fp32_fn = is_official_fp32_key
        ep_suffixes = _OFFICIAL_EP_SHARD_SUFFIXES
    elif mode == "preview":
        key_fn = map_preview_key
        is_fp32_fn = is_preview_fp32_key
        ep_suffixes = _PREVIEW_EP_SHARD_SUFFIXES
    elif mode == "refiner":
        key_fn = map_refiner_key
        is_fp32_fn = is_preview_fp32_key
        ep_suffixes = ()
    else:
        raise ValueError(f"Unsupported MAGI-2 loader mode: {mode!r}")

    weight_map = read_weight_map(checkpoint_dir)
    units: dict[str, dict[str, list[tuple[str, str]]]] = defaultdict(lambda: defaultdict(list))
    dropped = 0
    for source_name, path in weight_map.items():
        target = key_fn(source_name)
        if not target:
            dropped += 1
            continue
        units[unit_key(target)][path].append((source_name, target))
    if dropped:
        logger.info(f"[magi2] skipped {dropped} raw non-EMA tensor(s) while reading {checkpoint_dir}")

    # Interleaving materializes gate/up in RAM. With partial CPU residency, cache a
    # spread of the otherwise file-backed down projections to avoid cyclic eviction.
    pinned_down = set()
    if mode == "official" and not pin_cpu and pin_expert_down_blocks:
        streamed = [i for i in arch_config.moe_layers if not resident_block_indices or i not in resident_block_indices]
        pinned_down = {streamed[i] for i in uniform_resident_indices(len(streamed), pin_expert_down_blocks)}
    mm_set = set(arch_config.mm_layers)
    num_modality = arch_config.num_modality
    unit_names = sorted(units, key=unit_sort_key)
    total_units = len(unit_names)
    t_start = time.perf_counter()

    # Hybrid host residency (hybrid_host_offload=True or MAGI2_HYBRID_HOST=1, pin_cpu=True): EP expert
    # shards are private and get page-locked per rank, while untouched dense tensors stay shared mmap
    # views so all ranks read the same page cache instead of holding 8 private pinned copies.
    hybrid_host = pin_cpu and (hybrid_host_offload or os.environ.get("MAGI2_HYBRID_HOST", "0") == "1")
    hybrid_views: set[str] = set()  # target names of the current unit that are shared mmap views

    def read_shard(item: tuple[str, list[tuple[str, str]]]) -> dict[str, torch.Tensor]:
        path, entries = item
        out: dict[str, torch.Tensor] = {}
        if not pin_cpu:
            for source_name, target_name in entries:
                row_range = shard.row_range if (ep_suffixes and target_name.removesuffix("_scale").endswith(ep_suffixes)) else None
                out[target_name] = _read_rows_mmap(path, source_name, row_range=row_range)
            return out
        if hybrid_host:
            expert_entries: list[tuple[str, str, tuple[int, int]]] = []
            for source_name, target_name in entries:
                row_range = shard.row_range if (ep_suffixes and target_name.removesuffix("_scale").endswith(ep_suffixes)) else None
                if row_range is None:
                    out[target_name] = _read_rows_mmap(path, source_name, row_range=None)
                    hybrid_views.add(target_name)
                else:
                    expert_entries.append((source_name, target_name, row_range))
            if expert_entries:
                with safe_open(path, framework="pt") as handle:
                    for source_name, target_name, row_range in expert_entries:
                        out[target_name] = _read_rows(handle, source_name, row_range=row_range)
            return out
        with safe_open(path, framework="pt") as handle:
            for source_name, target_name in entries:
                row_range = shard.row_range if (ep_suffixes and target_name.removesuffix("_scale").endswith(ep_suffixes)) else None
                out[target_name] = _read_rows(handle, source_name, row_range=row_range)
        return out

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for unit_idx, uname in enumerate(unit_names, start=1):
            unit_by_shard = units[uname]
            block_idx: int | None = int(uname.split(".", 1)[1]) if uname.startswith("blocks.") else None
            if resident_block_indices is not None:
                is_res = (block_idx in resident_block_indices) if block_idx is not None else bool(adapters_on_device)
                unit_device = device if is_res else torch.device("cpu")
            else:
                unit_device = device

            hybrid_views.clear()
            raw: dict[str, torch.Tensor] = {}
            if len(unit_by_shard) == 1:
                raw.update(read_shard(next(iter(unit_by_shard.items()))))
            else:
                for shard_state in pool.map(read_shard, unit_by_shard.items()):
                    raw.update(shard_state)

            if mode == "preview":
                raw = _relayout_preview_experts(raw)
            # Reference snapshot: a tensor still identical to its raw read was not transformed, so an
            # mmap-view entry is still the shared view and must not be pinned privately.
            orig_refs: dict[str, torch.Tensor] | None = dict(raw) if hybrid_host else None

            unit_dict: dict[str, torch.Tensor] = {}
            already_pinned: set[str] = set()
            exact_pin_cpu = unit_device.type == "cpu" and (hybrid_host or (pin_cpu and os.environ.get("MAGI2_EXACT_PIN", "1") == "1" and torch.version.cuda is None))
            for name in list(raw.keys()):
                tensor = raw.pop(name)
                dtype = torch.float32 if is_fp32_fn(name) else param_dtype

                if mode == "official":
                    # Quantization scales follow the same EP slice, modality split and SwiGLU permutation as their weights.
                    weight_key = name.removesuffix("_scale")
                    if weight_key != name:
                        dtype = tensor.dtype if tensor.dtype == torch.float8_e4m3fn else torch.float32
                    elif tensor.dtype in (torch.float8_e4m3fn, torch.uint8):
                        if f"{name}_scale" not in raw and f"{name}_scale" not in unit_dict:
                            raise ValueError(f"Missing quantization scales for {name}")
                        dtype = tensor.dtype

                    # Online BF16 -> 128x128 blockwise FP8 quantization on GPU during streaming load.
                    if (
                        fp8_blockwise
                        and weight_key == name
                        and not is_fp32_fn(name)
                        and tensor.dtype != torch.float8_e4m3fn
                        and tensor.ndim in (2, 3)
                        and tensor.shape[-2] % 128 == 0
                        and tensor.shape[-1] % 128 == 0
                    ):
                        from lightx2v.models.networks.magi2.kernels import quantize_weight_fp8_128x128

                        quant_dev = device if device.type != "cpu" else unit_device
                        if weight_key.endswith(".moe_mlp.experts.w13_weight") and tensor.ndim == 3:
                            # Chunked GPU interleave + 128x128 quantization keeps transient VRAM under ~0.5 GiB.
                            le, two_inter, d = tensor.shape
                            q_all = torch.empty((le, two_inter, d), dtype=torch.float8_e4m3fn, device=quant_dev)
                            s_all = torch.empty((le, two_inter // 128, d // 128), dtype=torch.float32, device=quant_dev)
                            chunk_e = 128
                            for es in range(0, le, chunk_e):
                                ee = min(es + chunk_e, le)
                                sub = _interleave_expert_gate_up(tensor[es:ee].to(device=quant_dev, dtype=dtype))
                                q_sub, s_sub = quantize_weight_fp8_128x128(sub)
                                q_all[es:ee] = q_sub
                                s_all[es:ee] = s_sub
                                del sub, q_sub, s_sub
                            del tensor
                            q_t, s_t = q_all, s_all
                        else:
                            t_dev = tensor.to(device=quant_dev, dtype=dtype)
                            del tensor
                            if weight_key.endswith(".mlp.up_gate_proj.weight"):
                                m_cnt = num_modality if (block_idx is not None and block_idx in mm_set) else 1
                                t_dev = _interleave_grouped_gate_up(t_dev, num_modality=m_cnt)
                            elif weight_key.endswith(".mlp.shared_expert_fc1.weight"):
                                t_dev = _interleave_grouped_gate_up(t_dev, num_modality=1)
                            elif weight_key.endswith(".mlp.modality_specific_shared_expert_fc1.weight"):
                                t_dev = _interleave_grouped_gate_up(t_dev, num_modality=num_modality)
                            q_t, s_t = quantize_weight_fp8_128x128(t_dev)
                            del t_dev
                        if unit_device.type == "cpu":
                            q_t = q_t.to("cpu")
                            s_t = s_t.to("cpu")
                        unit_dict[name] = q_t
                        unit_dict[f"{name}_scale"] = s_t
                        continue

                    # Online BF16 -> per-row INT8 (pre-transposed) for Biren BR166M MoE experts:
                    # halves host RAM (864 GiB -> 432 GiB), H2D transfer, and BR166M dual-die VRAM.
                    if (
                        biren_w8a16_moe
                        and weight_key == name
                        and tensor.ndim == 3
                        and (weight_key.endswith(".moe_mlp.experts.w13_weight") or weight_key.endswith(".moe_mlp.experts.w2"))
                    ):
                        is_w13 = weight_key.endswith(".moe_mlp.experts.w13_weight")
                        # Chunk over local experts on CPU (interleave + quantize per 64-expert slice -> <0.3 GiB transient RAM).
                        le, out_d, in_d = tensor.shape
                        q_t = torch.empty((le, in_d, out_d), dtype=torch.int8)
                        s_t = torch.empty((le, 1, out_d), dtype=torch.bfloat16)
                        chunk_e = 64
                        for es in range(0, le, chunk_e):
                            ee = min(es + chunk_e, le)
                            sub_t = tensor[es:ee]
                            if is_w13:
                                sub_t = _interleave_expert_gate_up(sub_t)
                            sub = sub_t.float()
                            sc = (sub.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
                            qi = torch.clamp((sub / sc).round(), -127, 127).to(torch.int8)
                            q_t[es:ee] = qi.transpose(1, 2).contiguous()
                            s_t[es:ee] = sc.to(torch.bfloat16).transpose(1, 2).contiguous()
                            del sub, sc, qi
                        del tensor
                        if unit_device.type != "cpu":
                            q_t = q_t.to(device=unit_device)
                            s_t = s_t.to(device=unit_device)
                        unit_dict[name] = q_t
                        unit_dict[f"{name}_scale"] = s_t
                        continue

                    if unit_device.type not in ("cpu", "supa"):
                        # Move resident weights to device first so gate/up interleaving runs at HBM bandwidth.
                        tensor = tensor.to(device=unit_device, dtype=dtype)
                        if name.endswith(".attention.attn.sinks") and tensor.ndim == 1:
                            tensor = tensor.unsqueeze(0)
                        elif weight_key.endswith(".mlp.up_gate_proj.weight"):
                            m_cnt = num_modality if (block_idx is not None and block_idx in mm_set) else 1
                            tensor = _interleave_grouped_gate_up(tensor, num_modality=m_cnt)
                        elif weight_key.endswith(".mlp.shared_expert_fc1.weight"):
                            tensor = _interleave_grouped_gate_up(tensor, num_modality=1)
                        elif weight_key.endswith(".mlp.modality_specific_shared_expert_fc1.weight"):
                            tensor = _interleave_grouped_gate_up(tensor, num_modality=num_modality)
                        elif weight_key.endswith(".moe_mlp.experts.w13_weight"):
                            tensor = _interleave_expert_gate_up(tensor)
                        unit_dict[name] = tensor
                        continue

                    if exact_pin_cpu and weight_key.endswith(".moe_mlp.experts.w13_weight") and tensor.ndim == 3:
                        unit_dict[name] = _pinned_exact_interleave_expert(tensor, dtype=dtype, pool=pool)
                        already_pinned.add(name)
                        del tensor
                        continue

                    if name.endswith(".attention.attn.sinks") and tensor.ndim == 1:
                        tensor = tensor.unsqueeze(0)
                    elif weight_key.endswith(".mlp.up_gate_proj.weight"):
                        m_cnt = num_modality if (block_idx is not None and block_idx in mm_set) else 1
                        tensor = _interleave_grouped_gate_up(tensor, num_modality=m_cnt)
                    elif weight_key.endswith(".mlp.shared_expert_fc1.weight"):
                        tensor = _interleave_grouped_gate_up(tensor, num_modality=1)
                    elif weight_key.endswith(".mlp.modality_specific_shared_expert_fc1.weight"):
                        tensor = _interleave_grouped_gate_up(tensor, num_modality=num_modality)
                    elif weight_key.endswith(".moe_mlp.experts.w13_weight"):
                        tensor = _interleave_expert_gate_up(tensor)
                    elif block_idx in pinned_down and name.endswith(".moe_mlp.experts.w2") and unit_device.type == "cpu":
                        tensor = tensor.pin_memory()
                else:
                    if is_preview_rms_norm_key(name):
                        tensor = tensor.to(dtype=dtype) + 1.0

                unit_dict[name] = tensor.to(device=unit_device, dtype=dtype)
            del raw

            if unit_device.type == "cpu" and not pin_cpu:
                yield uname, _UnpinnedCPUWeightMap(unit_dict)
            elif unit_device.type == "cpu" and hybrid_host:
                # Experts (and any transformed tensor) -> exact page-locked private copies; untouched
                # dense tensors remain shared mmap views (one page-cache copy for all ranks).
                pinned_b = shared_b = 0
                for _k in list(unit_dict):
                    t = unit_dict[_k]
                    if _k in already_pinned:
                        pinned_b += t.numel() * t.element_size()
                        continue
                    if _k in hybrid_views and orig_refs is not None and orig_refs.get(_k) is t:
                        shared_b += t.numel() * t.element_size()
                        continue
                    unit_dict[_k] = _pinned_exact(t, pool=pool)
                    pinned_b += unit_dict[_k].numel() * unit_dict[_k].element_size()
                if unit_idx % 10 == 0 or pinned_b + shared_b > 8 << 30:
                    logger.info(f"[magi2 hybrid] {uname}: pinned {pinned_b / 2**30:.2f} GiB, shared views {shared_b / 2**30:.2f} GiB")
                yield uname, _UnpinnedCPUWeightMap(unit_dict)
            elif unit_device.type == "cpu" and os.environ.get("MAGI2_EXACT_PIN", "1") == "1" and torch.version.cuda is None:
                # MUSA path: page-lock each streamed tensor at its exact size here and hand the
                # operators an adopting map, instead of letting every operator re-pin through
                # torch's power-of-two pinned cache.
                for _k in list(unit_dict):
                    if _k not in already_pinned:
                        unit_dict[_k] = _pinned_exact(unit_dict[_k], pool=pool)
                yield uname, _UnpinnedCPUWeightMap(unit_dict)
            else:
                yield uname, unit_dict

            if unit_idx % 10 == 0 or unit_idx == total_units:
                logger.info(f"[magi2] loaded {unit_idx}/{total_units} units ({uname}) from {checkpoint_dir} in {time.perf_counter() - t_start:.1f}s")
