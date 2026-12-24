"""Safetensors metadata and key transforms shared by the LTX encoders and VAEs."""

import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import NamedTuple, Protocol, TypeVar

import torch
from safetensors import safe_open

ModelType = TypeVar("ModelType")


class ModelConfigurator(Protocol[ModelType]):
    @classmethod
    def from_config(cls, config: dict) -> ModelType: ...


class KeyValueOperationResult(NamedTuple):
    new_key: str
    new_value: torch.Tensor


KeyValueOperation = Callable[[str, torch.Tensor], list[KeyValueOperationResult]]


@dataclass(frozen=True, slots=True)
class SDOps:
    """Select original keys, apply ordered renames, then run the first matching operation."""

    name: str
    matchers: tuple[tuple[str, str], ...] = ()
    replacements: tuple[tuple[str, str], ...] = ()
    operations: tuple[tuple[str, str, KeyValueOperation], ...] = ()

    def with_matching(self, prefix: str = "", suffix: str = "") -> "SDOps":
        return replace(self, matchers=(*self.matchers, (prefix, suffix)))

    def with_replacement(self, content: str, replacement: str) -> "SDOps":
        return replace(self, replacements=(*self.replacements, (content, replacement)))

    def with_kv_operation(self, operation: KeyValueOperation, key_prefix: str = "", key_suffix: str = "") -> "SDOps":
        return replace(self, operations=(*self.operations, (key_prefix, key_suffix, operation)))

    def apply_to_key(self, key: str) -> str | None:
        if not any(key.startswith(prefix) and key.endswith(suffix) for prefix, suffix in self.matchers):
            return None
        for content, replacement in self.replacements:
            key = key.replace(content, replacement)
        return key

    def apply_to_key_value(self, key: str, value: torch.Tensor) -> list[KeyValueOperationResult]:
        for prefix, suffix, operation in self.operations:
            if key.startswith(prefix) and key.endswith(suffix):
                return operation(key, value)
        return [KeyValueOperationResult(key, value)]


def read_ltx2_config(path: str) -> dict:
    with safe_open(path, framework="pt") as f:
        metadata = f.metadata() or {}
    if "config" not in metadata:
        raise ValueError(f"{path} is missing safetensors metadata 'config'")
    return json.loads(metadata["config"])


def load_ltx2_weights(path: str | list[str], sd_ops: SDOps | None = None, *, device, dtype=None) -> dict[str, torch.Tensor]:
    weights = {}
    for shard in path if isinstance(path, list) else [path]:
        with safe_open(shard, framework="pt", device=str(device)) as f:
            for name in f.keys():
                key = sd_ops.apply_to_key(name) if sd_ops else name
                if key is None:
                    continue
                value = f.get_tensor(name)
                pairs = sd_ops.apply_to_key_value(key, value) if sd_ops else [(key, value)]
                for target, tensor in pairs:
                    weights[target] = tensor.to(dtype=dtype) if dtype is not None else tensor
    return weights
