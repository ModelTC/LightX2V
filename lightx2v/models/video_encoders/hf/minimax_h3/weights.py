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

"""Small, dependency-free loader for MiniMax-H3 safetensors components.

The released H3 component directories may contain either one safetensors file
or several indexed shards.  The VAE inference wrappers are decode-only, so
loading an entire shard into a temporary state dict would waste many gigabytes
on encoder weights.  This helper scans the files and assigns only the exact
parameters/buffers present in the target module, one tensor at a time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from safetensors import safe_open

from lightx2v.common.offload.cpu_weight_store import open_cpu_shard
from lightx2v.models.video_encoders.hf.minimax_h3.fp8_encoder_conv_policy import (
    FP8_ENCODER_CONV_PROFILE_METADATA_KEY,
    FP8_ENCODER_CONV_WEIGHT_QMAX_METADATA_KEY,
)


@dataclass(frozen=True)
class SafetensorsSubsetReport:
    component_dir: Path
    files: tuple[Path, ...]
    loaded_keys: tuple[str, ...]
    ignored_keys: int


@dataclass(frozen=True)
class Fp8EncoderConvCheckpointInfo:
    """FP8 Conv3D weights and optional numerical constraints in a checkpoint."""

    quantized_module_names: tuple[str, ...]
    checkpoint_profile: str | None
    weight_qmax: float | None


def _component_files(component_dir: str | Path) -> tuple[Path, ...]:
    component_dir = Path(component_dir)
    if component_dir.is_file():
        return (component_dir,)
    if not component_dir.is_dir():
        raise FileNotFoundError(f"MiniMax-H3 checkpoint does not exist: {component_dir}")
    files = tuple(sorted(component_dir.glob("*.safetensors")))
    if not files:
        raise FileNotFoundError(f"No safetensors weights found in MiniMax-H3 component directory: {component_dir}")
    return files


def _assign_tensor(module: nn.Module, key: str, tensor: torch.Tensor) -> None:
    parent_name, _, name = key.rpartition(".")
    parent = module.get_submodule(parent_name) if parent_name else module
    if name in parent._parameters:
        old_parameter = parent._parameters[name]
        requires_grad = False if old_parameter is None else old_parameter.requires_grad
        parent._parameters[name] = nn.Parameter(tensor, requires_grad=requires_grad)
    elif name in parent._buffers:
        parent._buffers[name] = tensor
    else:
        raise KeyError(f"Cannot assign checkpoint tensor {key!r}: it is not a parameter or buffer")


_SAFETENSORS_DTYPES = {
    torch.float64: "F64",
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.float8_e4m3fn: "F8_E4M3",
    torch.bool: "BOOL",
}


def _expected_specs(module: nn.Module) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    return {key: (tuple(value.shape), value.dtype) for key, value in module.state_dict().items()}


def inspect_fp8_encoder_conv_checkpoint(
    checkpoint_path: str | Path,
) -> Fp8EncoderConvCheckpointInfo | None:
    """Find quantized H3 Encoder Conv3D weights without loading them."""

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        return None
    with safe_open(checkpoint_path, framework="pt", device="cpu") as checkpoint:
        metadata = checkpoint.metadata() or {}
        checkpoint_profile = metadata.get(FP8_ENCODER_CONV_PROFILE_METADATA_KEY)
        try:
            weight_qmax = float(metadata[FP8_ENCODER_CONV_WEIGHT_QMAX_METADATA_KEY])
        except (KeyError, TypeError, ValueError):
            weight_qmax = None

        keys = set(checkpoint.keys())
        quantized_module_names = []
        scale_keys = sorted(key for key in keys if key.startswith("encoder.") and key.endswith(".weight_scale"))
        for scale_key in scale_keys:
            weight_key = scale_key.removesuffix("_scale")
            if weight_key not in keys:
                raise KeyError(f"MiniMax-H3 FP8 Encoder Conv3D checkpoint is missing {weight_key!r}")
            weight = checkpoint.get_slice(weight_key)
            if len(weight.get_shape()) != 5 or str(weight.get_dtype()) != "F8_E4M3":
                raise TypeError(f"MiniMax-H3 FP8 Encoder Conv3D weight {weight_key!r} must be 5D float8_e4m3fn")
            module_name = weight_key.removeprefix("encoder.").removesuffix(".weight")
            quantized_module_names.append(module_name)
    if not quantized_module_names:
        return None
    return Fp8EncoderConvCheckpointInfo(
        tuple(quantized_module_names),
        checkpoint_profile,
        weight_qmax,
    )


def validate_safetensors_subset(module: nn.Module, component_dir: str | Path, *, key_mapping: dict[str, str] | None = None, cpu_weight_store=None, layout="native") -> SafetensorsSubsetReport:
    """Validate keys, shapes and dtypes, optionally mapping checkpoint keys to module names."""

    files = _component_files(component_dir)
    key_mapping = key_mapping or {}
    expected = _expected_specs(module)
    expected_roots = {key.partition(".")[0] for key in expected}
    found: set[str] = set()
    unexpected: list[str] = []
    ignored = 0

    for filename in files:
        with open_cpu_shard(filename, cpu_weight_store, layout=layout) as checkpoint:
            for key in checkpoint.keys():
                parameter_key = key_mapping.get(key, key)
                if parameter_key not in expected:
                    if parameter_key.partition(".")[0] in expected_roots:
                        unexpected.append(key)
                    else:
                        ignored += 1
                    continue
                tensor_slice = checkpoint.get_slice(key)
                shape = tuple(tensor_slice.get_shape())
                expected_shape, expected_dtype = expected[parameter_key]
                if shape != expected_shape:
                    raise ValueError(f"Shape mismatch for {key!r}: model expects {expected_shape}, checkpoint contains {shape}")
                checkpoint_dtype = str(tensor_slice.get_dtype())
                if checkpoint_dtype != _SAFETENSORS_DTYPES.get(expected_dtype):
                    raise TypeError(f"Dtype mismatch for {key!r}: model expects {expected_dtype}, checkpoint contains {checkpoint_dtype}")
                if parameter_key in found:
                    unexpected.append(f"duplicate:{key}")
                found.add(parameter_key)

    missing = sorted(set(expected) - found)
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing={missing[:20]}{' ...' if len(missing) > 20 else ''}")
        if unexpected:
            details.append(f"unexpected={unexpected[:20]}{' ...' if len(unexpected) > 20 else ''}")
        raise RuntimeError("MiniMax-H3 checkpoint does not match the native module: " + ", ".join(details))

    return SafetensorsSubsetReport(Path(component_dir), files, tuple(sorted(found)), ignored)


def load_safetensors_subset(
    module: nn.Module, component_dir: str | Path, *, key_mapping: dict[str, str] | None = None, cpu_weight_store=None, layout="native", register_cuda=False
) -> SafetensorsSubsetReport:
    """Load exactly ``module.state_dict()`` from one or more original H3 shards.

    ``key_mapping`` maps checkpoint keys to module parameter/buffer names.
    This also supports a module constructed on the ``meta`` device: each meta
    parameter is replaced directly by its CPU checkpoint tensor, avoiding a
    second full-size initialized copy of the VAE.
    """

    key_mapping = key_mapping or {}
    report = validate_safetensors_subset(module, component_dir, key_mapping=key_mapping, cpu_weight_store=cpu_weight_store, layout=layout)
    expected = set(module.state_dict())
    loaded: set[str] = set()

    for filename in report.files:
        with open_cpu_shard(filename, cpu_weight_store, layout=layout, register_cuda=register_cuda) as checkpoint:
            for key in checkpoint.keys():
                parameter_key = key_mapping.get(key, key)
                if parameter_key not in expected:
                    continue
                _assign_tensor(module, parameter_key, checkpoint.get_tensor(key))
                loaded.add(parameter_key)

    # validate_safetensors_subset already checked this, but keep the invariant
    # local to the mutating operation as well.
    missing = sorted(expected - loaded)
    if missing:
        raise RuntimeError(f"Failed to load MiniMax-H3 tensors: {missing[:20]}")
    return SafetensorsSubsetReport(report.component_dir, report.files, tuple(sorted(loaded)), report.ignored_keys)


def load_shared_video_vae(module, component_dir, config):
    """Convert directly into shared CPU storage using the existing dtype policy."""
    from lightx2v.common.offload.shared_weight_coordinator import coordinate_rank_local_error
    from lightx2v.common.offload.shared_weight_map import validate_shared_operator_views
    from lightx2v.models.networks.minimax_h3.shared_block_weights import load_h3_shared_weights

    expected = _expected_specs(module)
    # Still on meta: determine final parameter dtypes without any payload copy.
    module._prepare_inference_weights(use_channels_last_encoder=False)
    runtime_dtypes = {name: dtype for name, (_, dtype) in _expected_specs(module).items()}
    weights = load_h3_shared_weights(component_dir, config, "video_vae", expected=expected, runtime_dtypes=runtime_dtypes)
    error = None
    try:
        for name in expected:
            _assign_tensor(module, name, weights.take(name))
        validate_shared_operator_views(weights, module.state_dict())
    except Exception as exc:
        error = exc
    try:
        coordinate_rank_local_error("H3 video VAE parameter binding", error)
    except BaseException:
        weights.owner.close()
        raise
    module.shared_cpu_weight_owner = weights.owner
    return SafetensorsSubsetReport(Path(component_dir), _component_files(component_dir), tuple(sorted(expected)), 0)
