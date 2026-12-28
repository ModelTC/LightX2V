# SPDX-License-Identifier: Apache-2.0
"""Safetensors inspection, arch resolution, and per-unit EP streaming loader for MAGI-2."""

from __future__ import annotations

import json
import os
import re
import time
from collections import defaultdict
from collections.abc import MutableMapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from typing import Any, Iterator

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
from lightx2v.utils.parallel import is_main_process
from lightx2v_platform.base.global_var import PLATFORM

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
    """Pass file-backed or already pinned CPU tensors to WeightModule.load() without copying."""

    def __init__(self, data: dict[str, torch.Tensor]) -> None:
        self._data = data

    def is_shared(self, key: str) -> bool:
        return key in self._data and self._data[key].device.type == "cpu"

    def take(self, key: str) -> torch.Tensor:
        # consume_weight checks is_shared after take. Keep the view until this unit is loaded.
        return self._data[key]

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


def checkpoint_shapes(checkpoint_dir: str) -> dict[str, tuple[int, ...]]:
    """Read tensor shapes from safetensors headers without loading tensor payloads."""
    by_file: dict[str, list[str]] = defaultdict(list)
    for name, path in read_weight_map(checkpoint_dir).items():
        by_file[path].append(name)
    shapes: dict[str, tuple[int, ...]] = {}
    for path, names in by_file.items():
        with safe_open(path, framework="pt") as handle:
            for name in names:
                shapes[name] = tuple(handle.get_slice(name).get_shape())
    return shapes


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


def release_host_memory() -> None:
    """Release temporary heap allocations between staged model loads."""
    import ctypes
    import gc

    gc.collect()
    try:
        ctypes.CDLL(None).malloc_trim(0)
    except (AttributeError, OSError):
        pass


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
    if fp8_blockwise and PLATFORM != "musa":
        raise ValueError("fp8-mate requires PLATFORM=musa")
    if fp8_blockwise and (mode != "official" or any(name.endswith("_scale") for name in weight_map)):
        raise ValueError("fp8-mate requires an unquantized official MAGI-2 BF16 checkpoint")

    musa = None
    if mode == "official" and PLATFORM == "musa":
        from lightx2v_platform.ops.magi2.mthreads_musa.weights import MusaWeightLoader, quantize_weight

        musa = MusaWeightLoader(pin_cpu=pin_cpu, hybrid_host_offload=hybrid_host_offload, workers=max_workers)

    units: dict[str, dict[str, list[tuple[str, str]]]] = defaultdict(lambda: defaultdict(list))
    dropped = 0
    for source_name, path in weight_map.items():
        target = key_fn(source_name)
        if not target:
            dropped += 1
            continue
        units[unit_key(target)][path].append((source_name, target))
    is_rank0 = is_main_process()
    if dropped and is_rank0:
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

    def read_shard(item: tuple[str, list[tuple[str, str]]]) -> dict[str, torch.Tensor]:
        path, entries = item
        out: dict[str, torch.Tensor] = {}
        if musa is not None and musa.use_mmap:
            views = musa.mapped_shard(path)
            for source_name, target_name in entries:
                tensor = views[source_name]
                if shard.row_range is not None and target_name.removesuffix("_scale").endswith(ep_suffixes):
                    start, end = shard.row_range
                    if end > tensor.shape[0]:
                        raise ValueError(f"{source_name}: expert shard rows [{start}, {end}) exceed {tensor.shape[0]}")
                    tensor = tensor[start:end]
                out[target_name] = tensor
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

            raw: dict[str, torch.Tensor] = {}
            if len(unit_by_shard) == 1:
                raw.update(read_shard(next(iter(unit_by_shard.items()))))
            else:
                for shard_state in pool.map(read_shard, unit_by_shard.items()):
                    raw.update(shard_state)

            if mode == "preview":
                raw = _relayout_preview_experts(raw)

            exact_pin = musa is not None and musa.exact_pin and unit_device.type == "cpu"
            unit_dict: dict[str, torch.Tensor] = {}
            for name in list(raw.keys()):
                tensor = raw.pop(name)
                keep_fp32 = is_fp32_fn(name)
                dtype = torch.float32 if keep_fp32 else param_dtype

                if mode == "official":
                    # MATE block scales apply to the final 128-row groups. Interleave
                    # the BF16 rows before quantizing, never permute block scales.
                    if fp8_blockwise and tensor.dtype not in (torch.bfloat16, torch.float32):
                        raise ValueError(f"fp8-mate requires unquantized weights, got {tensor.dtype} for {name}")
                    if fp8_blockwise and not keep_fp32:
                        by_modality = (block_idx in mm_set and name.endswith(".mlp.up_gate_proj.weight")) or name.endswith(".mlp.modality_specific_shared_expert_fc1.weight")
                        modalities = num_modality if by_modality else 1
                        q, scales = quantize_weight(name, tensor, device, num_modality=modalities)
                        for key, value in ((name, q), (f"{name}_scale", scales)):
                            value = value.to(unit_device)
                            unit_dict[key] = musa.pin(value, pool) if exact_pin else value
                        del q, scales, value, tensor
                        continue

                    # Per-channel scales follow the same EP slice and SwiGLU permutation as their weights.
                    weight_key = name.removesuffix("_scale")
                    if weight_key != name:
                        dtype = tensor.dtype if tensor.dtype == torch.float8_e4m3fn else torch.float32
                    elif tensor.dtype in (torch.float8_e4m3fn, torch.uint8):
                        if f"{name}_scale" not in raw and f"{name}_scale" not in unit_dict:
                            raise ValueError(f"Missing quantization scales for {name}")
                        dtype = tensor.dtype
                    if musa is not None and unit_device.type != "cpu":
                        tensor = tensor.to(device=unit_device, dtype=dtype)
                    if exact_pin and weight_key.endswith(".moe_mlp.experts.w13_weight"):
                        unit_dict[name] = musa.pin(tensor, pool, interleave=True, dtype=dtype)
                        del tensor
                        continue
                    if exact_pin:
                        original = tensor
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
                if exact_pin:
                    shared = musa.hybrid and unit_dict[name] is original and not weight_key.endswith(ep_suffixes)
                    if not shared:
                        unit_dict[name] = musa.pin(unit_dict[name], pool)
                    del original
            del raw

            if unit_device.type == "cpu" and (not pin_cpu or exact_pin):
                yield uname, _UnpinnedCPUWeightMap(unit_dict)
            else:
                yield uname, unit_dict

            if is_rank0 and (unit_idx % 10 == 0 or unit_idx == total_units):
                logger.info(f"[magi2] loaded {unit_idx}/{total_units} units ({uname}) from {checkpoint_dir} in {time.perf_counter() - t_start:.1f}s")
