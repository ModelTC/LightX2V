# SPDX-License-Identifier: Apache-2.0
"""Safetensors checkpoint inspection, EP row-slicing, and weight loading for MAGI-2 DiTs."""

from __future__ import annotations

import json
import os
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from functools import lru_cache
from types import MappingProxyType
from typing import Any

import torch
import torch.distributed as dist
from loguru import logger
from safetensors import safe_open
from torch import nn

from lightx2v.common.offload.module_adapter import assign_module_tensor
from lightx2v.models.networks.magi2.arch_config import Magi2PreviewArchConfig, Magi2RefinerArchConfig
from lightx2v.utils.parallel import is_main_process

_INDEX_NAME = "model.safetensors.index.json"
_SINGLE_NAME = "model.safetensors"

_CKPT_W_GATE = "W_gate"
_CKPT_W_UP = "W_up"
_CKPT_W_DOWN = "W_down"

_EP_SHARD_SUFFIXES = (
    "moe_mlp.router.gate",
    "moe_mlp.router.expert_bias",
    f"moe_mlp.{_CKPT_W_GATE}",
    f"moe_mlp.{_CKPT_W_UP}",
    f"moe_mlp.{_CKPT_W_DOWN}",
)

_LAYER_KEY_RE = re.compile(r"^block\.layers\.(\d+)\.(.+)$")
_RAW_EXPERT_BIAS_RE = re.compile(r"^block\.layers\.(\d+)\.mlp\.moe_mlp\.router\.expert_bias$")
_EMA_EXPERT_BIAS_RE = re.compile(r"^block\.layers\.(\d+)\.mlp\.moe_mlp\.router\.expert_bias_ema$")
_MHC_PHI_RE = re.compile(r"^(.*)\.mhc_phi_fused_(attn|mlp)$")
_MHC_PARAM_RE = re.compile(r"^(.*)\.mhc_(alpha|bias)_(pre|post|res)_(attn|mlp)$")
_SINKS_RE = re.compile(r"^(.*)\.attention\.sinks$")
_MOE_GATE_RE = re.compile(r"^(.*)\.moe_mlp\.gate$")


@dataclass(frozen=True)
class Magi2ExpertShard:
    """Head-major 1D EP slice specification for MAGI-2."""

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


def read_weight_map(checkpoint_dir: str) -> dict[str, str]:
    index_path = os.path.join(checkpoint_dir, _INDEX_NAME)
    if os.path.exists(index_path):
        with open(index_path) as f:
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


def infer_magi2_arch(shapes: dict[str, tuple[int, ...]]) -> dict[str, Any]:
    """Infer DiT architecture hyperparameters from safetensors shapes."""
    layers: dict[int, dict[str, tuple[int, ...]]] = defaultdict(dict)
    for name, shape in shapes.items():
        match = _LAYER_KEY_RE.match(name)
        if match:
            layers[int(match.group(1))][match.group(2)] = shape
    if not layers:
        raise ValueError("MAGI-2 DiT checkpoint has no block.layers.* tensors")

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


@lru_cache(maxsize=1)
def _checkpoint_arch(checkpoint_dir: str) -> MappingProxyType[str, Any]:
    # Configuration and model validation read the same set of shard headers.
    return MappingProxyType(infer_magi2_arch(checkpoint_shapes(checkpoint_dir)))


def load_magi2_resized_meta(checkpoint_dir: str, config: dict | None = None) -> dict[str, Any]:
    """Read optional ``magi2_preview_resized.json`` metadata alongside a resized checkpoint."""
    candidates: list[str] = []
    if config and config.get("magi2_arch_json"):
        candidates.append(str(config["magi2_arch_json"]))
    candidates.append(os.path.join(os.path.dirname(os.path.abspath(checkpoint_dir)), "magi2_preview_resized.json"))
    for path in candidates:
        if path and os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
    return {}


def resolve_preview_arch_config(checkpoint_dir: str, config: dict | None = None) -> Magi2PreviewArchConfig:
    """Resolve ``Magi2PreviewArchConfig`` from checkpoint tensor shapes and optional resized metadata."""
    inferred = _checkpoint_arch(checkpoint_dir)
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

    overrides = (config or {}).get("magi2_arch_overrides") or {}
    for k, v in overrides.items():
        if k in valid_fields:
            kwargs[k] = tuple(v) if k in ("mm_layers", "vae_stride") and isinstance(v, list) else v

    return Magi2PreviewArchConfig(**kwargs)


def _as_tuple(value: Any) -> Any:
    return tuple(value) if isinstance(value, (list, tuple)) else value


def check_magi2_arch(arch_config: Magi2PreviewArchConfig | Magi2RefinerArchConfig, checkpoint_dir: str) -> None:
    """Validate architecture config against safetensors header shapes before allocating weights."""
    inferred = _checkpoint_arch(checkpoint_dir)
    mismatched = [
        f"{field}: config {getattr(arch_config, field)!r}, checkpoint {value!r}"
        for field, value in inferred.items()
        if hasattr(arch_config, field) and _as_tuple(getattr(arch_config, field)) != _as_tuple(value)
    ]
    if mismatched:
        raise ValueError(f"{type(arch_config).__name__} mismatches checkpoint {checkpoint_dir}:\n  " + "\n  ".join(mismatched))


def _map_preview_key(source_name: str) -> str | None:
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


def _map_block_key(source_name: str) -> str | None:
    if source_name.startswith("block.layers."):
        return "blocks." + source_name[len("block.layers.") :]
    return source_name


def _named_tensors(model: nn.Module):
    yield from model.named_parameters()
    yield from model.named_buffers()


def _rms_norm_param_names(model: nn.Module) -> set[str]:
    from lightx2v.models.networks.magi2.layers import Magi2ModalityRMSNorm

    return {f"{module_name}.weight" for module_name, module in model.named_modules() if isinstance(module, Magi2ModalityRMSNorm)}


def _fp32_param_names(model: nn.Module) -> set[str]:
    names: set[str] = set()
    for name, _ in _named_tensors(model):
        if name.startswith(("pre_adapter.", "post_adapter.")) or ".mhc_" in name or name.endswith((".router.gate", ".router.expert_bias", ".sinks")):
            names.add(name)
    return names | _rms_norm_param_names(model)


def assert_magi2_fp32_params(model: nn.Module) -> None:
    tensors = dict(_named_tensors(model))
    wrong = {name: tensors[name].dtype for name in sorted(_fp32_param_names(model)) if tensors[name].dtype != torch.float32}
    if wrong:
        raise ValueError(f"{type(model).__name__}: expected FP32 for sensitive tensors, got {wrong}")


def _assert_full_coverage(model: nn.Module, loaded: set[str]) -> None:
    required = {name for name, _ in _named_tensors(model)}
    missing = sorted(required - loaded)
    if missing:
        raise ValueError(f"{type(model).__name__}: {len(missing)} checkpoint tensor(s) missing, first: {missing[:8]}")
    unexpected = sorted(loaded - required)
    if unexpected:
        raise ValueError(f"{type(model).__name__}: {len(unexpected)} unexpected tensor(s), first: {unexpected[:8]}")


def _read_rows(handle, name: str, *, row_range: tuple[int, int] | None) -> torch.Tensor:
    if row_range is None:
        return handle.get_tensor(name)
    view = handle.get_slice(name)
    total_rows = view.get_shape()[0]
    start, end = row_range
    if end > total_rows:
        raise ValueError(f"{name}: expert shard rows [{start}, {end}) exceed {total_rows}; ep_size mismatches checkpoint")
    return view[start:end]


def _fuse_w13(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Interleave transposed gate and up projections: (E, H, I) -> (E, 2*I, H)."""
    experts, _, intermediate = gate.shape
    return torch.stack((gate.transpose(1, 2), up.transpose(1, 2)), dim=2).reshape(experts, 2 * intermediate, -1).contiguous()


def _transpose_w2(down: torch.Tensor) -> torch.Tensor:
    return down.transpose(1, 2).contiguous()


def _relayout_experts(raw: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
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
            state[f"{prefix}.moe_mlp.experts.w13_weight"] = _fuse_w13(tensor, up_tensor)
        elif name.endswith(up_suffix):
            prefix = name[: -len(up_suffix)]
            gate_tensor = raw.pop(f"{prefix}{gate_suffix}")
            state[f"{prefix}.moe_mlp.experts.w13_weight"] = _fuse_w13(gate_tensor, tensor)
        elif name.endswith(down_suffix):
            prefix = name[: -len(down_suffix)]
            state[f"{prefix}.moe_mlp.experts.w2"] = _transpose_w2(tensor)
        else:
            state[name] = tensor
    return state


def _unit_key(target_name: str) -> str:
    if target_name.startswith("blocks."):
        parts = target_name.split(".", 2)
        return f"{parts[0]}.{parts[1]}"
    return target_name.split(".", 1)[0]


def _unit_sort_key(unit: str) -> tuple[int, int, str]:
    if unit == "pre_adapter":
        return (0, 0, unit)
    if unit.startswith("blocks."):
        return (1, int(unit.split(".", 1)[1]), unit)
    if unit == "post_adapter":
        return (2, 0, unit)
    return (3, 0, unit)


def load_dit_weights_from_dir(
    model: nn.Module,
    *,
    checkpoint_dir: str,
    is_preview: bool,
    shard: Magi2ExpertShard,
    param_dtype: torch.dtype,
    device: torch.device,
    pin_cpu: bool = False,
    max_workers: int = 8,
    resident_block_indices: frozenset[int] | None = None,
    adapters_on_device: bool | None = None,
) -> nn.Module:
    """Load MAGI-2 Preview or Refiner weights lazily per-unit with EP sharding and exact dtype/norm rules."""
    weight_map = read_weight_map(checkpoint_dir)
    key_fn = _map_preview_key if is_preview else _map_block_key

    units: dict[str, dict[str, list[tuple[str, str]]]] = defaultdict(lambda: defaultdict(list))
    dropped = 0
    for source_name, path in weight_map.items():
        target = key_fn(source_name)
        if not target:
            dropped += 1
            continue
        units[_unit_key(target)][path].append((source_name, target))
    if dropped:
        logger.info(f"[magi2] skipped {dropped} raw non-EMA tensor(s) while reading {checkpoint_dir}")

    fp32_names = _fp32_param_names(model)
    rms_norm_names = _rms_norm_param_names(model)
    loaded: set[str] = set()
    unit_names = sorted(units, key=_unit_sort_key)
    total_units = len(unit_names)
    is_rank0 = is_main_process()
    t_load_start = time.perf_counter()

    def read_shard(item: tuple[str, list[tuple[str, str]]]) -> dict[str, torch.Tensor]:
        path, entries = item
        out: dict[str, torch.Tensor] = {}
        with safe_open(path, framework="pt") as handle:
            for source_name, target_name in entries:
                row_range = shard.row_range if target_name.endswith(_EP_SHARD_SUFFIXES) else None
                out[target_name] = _read_rows(handle, source_name, row_range=row_range)
        return out

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for unit_idx, unit_name in enumerate(unit_names, start=1):
            unit_by_shard = units[unit_name]
            if resident_block_indices is not None:
                if unit_name.startswith("blocks."):
                    block_idx = int(unit_name.split(".", 1)[1])
                    is_res = block_idx in resident_block_indices
                else:
                    is_res = bool(adapters_on_device)
                unit_device = device if is_res else torch.device("cpu")
                unit_pin = pin_cpu and not is_res
            else:
                unit_device = device
                unit_pin = pin_cpu and (device.type == "cpu")

            unit_raw: dict[str, torch.Tensor] = {}
            if len(unit_by_shard) == 1:
                unit_raw.update(read_shard(next(iter(unit_by_shard.items()))))
            else:
                for shard_state in pool.map(read_shard, unit_by_shard.items()):
                    unit_raw.update(shard_state)

            unit_state = _relayout_experts(unit_raw) if is_preview else unit_raw
            del unit_raw

            for name in list(unit_state.keys()):
                tensor = unit_state.pop(name)
                dtype = torch.float32 if name in fp32_names else param_dtype
                tensor = tensor.to(device=unit_device, dtype=dtype)
                if name in rms_norm_names:
                    tensor = tensor + 1.0
                if unit_pin and tensor.device.type == "cpu":
                    tensor = tensor.pin_memory()
                assign_module_tensor(model, name, tensor)
                loaded.add(name)
            del unit_state
            if is_rank0 and (unit_idx % 10 == 0 or unit_idx == total_units):
                logger.info(f"[magi2] loaded {unit_idx}/{total_units} units ({unit_name}) from {checkpoint_dir} in {time.perf_counter() - t_load_start:.1f}s")

    _assert_full_coverage(model, loaded)
    assert_magi2_fp32_params(model)
    for param in model.parameters():
        param.requires_grad = False
    return model.eval()


def load_magi2_weights(model, checkpoint_dir, shard, device, *, offload_blocks, pin_memory, block_range=None, weight_group=None):
    """Read the distributed MAGI-2 weights in their native order and precision."""
    from .layers import GroupedLinear

    targets = model.state_dict()
    by_file = defaultdict(list)
    for source, path in read_weight_map(checkpoint_dir).items():
        name = _map_block_key(source)
        if block_range is not None:
            if name.startswith("blocks."):
                _, index, key = name.split(".", 2)
                if int(index) not in block_range:
                    continue
                name = f"blocks.{int(index) - block_range.start}.{key}"
            elif name.startswith(("pre_adapter.", "post_adapter.")) and name not in targets:
                continue
        by_file[path].append((source, name))
    loaded = set()
    for path, entries in sorted(by_file.items()):
        with safe_open(path, framework="pt") as handle:
            for source, name in entries:
                target = targets[name]
                # Both the router and its experts are sliced by the same head interval.
                rows = shard.row_range if ".moe_mlp." in name else None
                if weight_group is not None and rows is None and target.dtype == torch.bfloat16 and target.ndim == 2:
                    # Only the routed experts are already sharded. Gather the other linears on demand within one SP group.
                    module = model.get_submodule(name.removesuffix(".weight"))
                    if not isinstance(module, GroupedLinear) or target.size(0) % shard.ep_size:
                        raise ValueError(f"Cannot shard {source} across {shard.ep_size} ranks")
                    module.weight_group = weight_group
                    count = target.size(0) // shard.ep_size
                    rows = (shard.ep_rank * count, (shard.ep_rank + 1) * count)
                    target = target[:count]
                tensor = _read_rows(handle, source, row_range=rows)
                if tensor.shape != target.shape or tensor.dtype != target.dtype:
                    raise ValueError(f"{source}: checkpoint {tensor.shape} {tensor.dtype}, expected {target.shape} {target.dtype}")
                if not offload_blocks or not name.startswith("blocks."):
                    tensor = tensor.to(device)
                if pin_memory and tensor.device.type == "cpu":
                    tensor = tensor.pin_memory()
                assign_module_tensor(model, name, tensor)
                loaded.add(name)
    _assert_full_coverage(model, loaded)
