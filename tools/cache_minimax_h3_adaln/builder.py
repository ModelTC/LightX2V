import json
import os
import shutil
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from loguru import logger
from safetensors import safe_open
from safetensors.torch import save_file

from lightx2v.common.ops.mm.mm_weight import MMWeight
from lightx2v.models.networks.minimax_h3.adaln_cache import (
    _block_key,
    _expected_norm_out_shape,
    _expected_table_shape,
    _norm_out_key,
    _timesteps_from_bits,
    _validate_cache,
    checkpoint_files,
    resolve_adaln_cache,
)
from lightx2v.models.networks.minimax_h3.adaln_profiles import cache_plan
from lightx2v.models.networks.minimax_h3.infer.pre_infer import timestep_embedding
from lightx2v.models.networks.minimax_h3.lora import merge_lora_weight
from lightx2v.utils.envs import DTYPE_MAP
from lightx2v_platform.base.global_var import AI_DEVICE


class _CheckpointTensors:
    """Read individual tensors without materializing the whole checkpoint."""

    def __init__(self, files: list[Path], layout):
        self.files = files
        self.tensors = torch.load(files[0], mmap=True, weights_only=True, map_location="cpu") if len(files) == 1 and files[0].suffix == ".pt" else None
        self.locations = self._find_locations() if self.tensors is None else {}
        self.layout = layout
        if layout == "streamrender_release":
            from lightx2v.models.networks.minimax_h3.streamrender.weights import native_weight_names

            self.native_to_source = {native: source for source in self.locations for native in native_weight_names(source)}
        elif layout == "minimax_h3_image":
            from lightx2v.models.networks.minimax_h3_image.checkpoint import convert_transformer_tensor

            # These projections only rename keys; native checkpoints already
            # use the requested names and need no conversion.
            self.native_to_source = {
                native: source
                for source in self.locations
                if source.startswith(("time_embedder.", "final_layer.adaln_proj.linear.")) or (source.startswith("blocks.") and ".adaln_proj.linear." in source)
                for native in convert_transformer_tensor(source, torch.empty(0), {})
            }

    def _find_locations(self) -> dict[str, Path]:
        # Read only the selected files' headers; a neighboring index may
        # describe a different checkpoint.
        locations = {}
        for path in self.files:
            with safe_open(path, framework="pt", device="cpu") as source:
                for name in source.keys():
                    if name in locations:
                        raise ValueError(f"Duplicate checkpoint tensor {name!r}: {locations[name]} and {path}")
                    locations[name] = path
        return locations

    def get(self, name: str, *, dtype=torch.bfloat16) -> torch.Tensor:
        if self.tensors is not None:
            tensor = self.tensors[name]
        else:
            source_name = self.native_to_source.get(name, name) if self.layout in ("streamrender_release", "minimax_h3_image") else name
            path = self.locations[source_name]
            with safe_open(path, framework="pt", device="cpu") as source:
                tensor = source.get_tensor(source_name)
            if self.layout == "streamrender_release":
                from lightx2v.models.networks.minimax_h3.streamrender.weights import remap_streamrender_weight

                tensor = remap_streamrender_weight(source_name, tensor)[name]
        return tensor.to(device=AI_DEVICE, dtype=dtype)


def _linear(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    # ADALN CACHE SYNC: Match the transpose, bias, output dtype, and operation
    # order of the online Default MMWeight.apply path. Do not change this
    # independently of MiniMax-H3's online modulation projections.
    output = torch.empty(
        (input_tensor.shape[0], weight.shape[0]),
        dtype=input_tensor.dtype,
        device=input_tensor.device,
    )
    return torch.addmm(bias, input_tensor, weight.t(), out=output)


def _modulation_projection(spec, checkpoint, prefix):
    weight = checkpoint.get(f"{prefix}.weight")
    bias = checkpoint.get(f"{prefix}.bias")
    projection = MMWeight(f"{prefix}.weight", f"{prefix}.bias", lora_prefix=None)
    projection.weight, projection.bias = weight.t(), bias
    adapters = spec.get("lora_configs", [])
    mode = spec.get("lora_mode", "merge")
    if mode == "separate" and len(adapters) > 1:
        raise ValueError("H3 separate/consumer cache requires a single LoRA")
    for adapter in adapters:
        if prefix not in adapter["alphas"]:
            continue
        with safe_open(adapter["path"], framework="pt", device="cpu") as source:
            down = source.get_tensor(prefix + ".lora_A.default.weight")
            up = source.get_tensor(prefix + ".lora_B.default.weight")
        alpha = adapter["alphas"][prefix]
        dtype = DTYPE_MAP[spec["lora_dtype"]]
        if mode == "merge":
            merge_lora_weight(weight, up, down, alpha, adapter["strength"], lora_dtype=dtype, device=spec["lora_merge_device"])
        else:
            projection.register_lora(
                {
                    prefix + ".lora_down.weight": down.to(dtype),
                    prefix + ".lora_up.weight": up.to(dtype),
                    prefix + ".alpha": torch.tensor(alpha, dtype=dtype),
                },
                adapter["strength"],
            )
    return projection


@torch.inference_mode()
def build_cache_tables(spec: dict, checkpoint: _CheckpointTensors) -> dict[str, torch.Tensor]:
    """Compute block AdaLN and final-norm tables, returning CPU tensors."""
    # ADALN CACHE SYNC: Keep activation placement and casts aligned with
    # the three online infer modules named in this file's contract.
    time_weight_1 = checkpoint.get("time_embedder.linear_1.weight", dtype=torch.float32)
    time_bias_1 = checkpoint.get("time_embedder.linear_1.bias", dtype=torch.float32)
    time_weight_2 = checkpoint.get("time_embedder.linear_2.weight", dtype=torch.float32)
    time_bias_2 = checkpoint.get("time_embedder.linear_2.bias", dtype=torch.float32)

    adaln_inputs = {}
    for entry in spec["entries"]:
        timesteps = _timesteps_from_bits(entry["timestep_bits"], AI_DEVICE)
        embedded = timestep_embedding(timesteps, spec["freq_dim"])
        temb = _linear(embedded, time_weight_1, time_bias_1)
        temb = _linear(F.silu(temb), time_weight_2, time_bias_2)
        adaln_inputs[entry["name"]] = F.silu(temb).to(torch.bfloat16)

    del time_weight_1, time_bias_1, time_weight_2, time_bias_2

    norm_out = _modulation_projection(spec, checkpoint, "norm_out.linear")
    cache_tables = {_norm_out_key(entry): norm_out.apply(adaln_inputs[entry["name"]]).to("cpu").contiguous() for entry in spec["entries"]}
    del norm_out

    # Only one full, unsharded block projection is resident at a time.
    for block_index in range(spec["num_layers"]):
        prefix = f"transformer_blocks.{block_index}.adaln_proj.linear"
        projection = _modulation_projection(spec, checkpoint, prefix)
        for entry in spec["entries"]:
            # Keep each unique-timestep batch separate, exactly as
            # online step_pre/clean_commit prepares it (one or two
            # rows for Stage3), rather than pooling entries together.
            modulation = projection.apply(adaln_inputs[entry["name"]])
            table = modulation.view(*_expected_table_shape(spec, entry))
            cache_tables[_block_key(block_index, entry)] = table.to("cpu").contiguous()
        del projection, modulation, table
        logger.info(
            "Built MiniMax-H3 AdaLN cache block {}/{}",
            block_index + 1,
            spec["num_layers"],
        )
    return cache_tables


@torch.inference_mode()
def build_pruned_h3_cache_tables(spec, source_path):
    """Evaluate the published pruned H3 time curve at the scheduled timesteps."""
    tables = {}
    with safe_open(source_path, framework="pt", device="cpu") as source:
        curve = source.get_tensor("adaln_t_table").to(device=AI_DEVICE, dtype=torch.float32)
        coordinates = {}
        for entry in spec["entries"]:
            t = _timesteps_from_bits(entry["timestep_bits"], AI_DEVICE)
            index = t.clamp(0, 1) * (len(curve) - 1)
            row = index.floor().long().clamp(max=len(curve) - 2)
            coordinates[entry["name"]] = torch.lerp(curve[row], curve[row + 1], (index - row).unsqueeze(1))
        for block in range(spec["num_layers"] + 1):
            final = block == spec["num_layers"]
            prefix = "final_layer.adaln_proj.linear" if final else f"blocks.{block}.adaln_proj.linear"
            weight = source.get_tensor(f"{prefix}.weight").to(device=AI_DEVICE, dtype=torch.float32)
            bias = source.get_tensor(f"{prefix}.bias").to(device=AI_DEVICE, dtype=torch.float32)
            for entry in spec["entries"]:
                key = _norm_out_key(entry) if final else _block_key(block, entry)
                shape = _expected_norm_out_shape(spec, entry) if final else _expected_table_shape(spec, entry)
                values = F.linear(coordinates[entry["name"]], weight, bias)
                tables[key] = values.reshape(shape).to(device="cpu", dtype=torch.bfloat16)
    return tables


def _cache_exists_error(cache_path: Path) -> FileExistsError:
    return FileExistsError(f"MiniMax-H3 AdaLN cache path already exists: {cache_path}. Use --overwrite to regenerate and replace the existing cache.")


def _remove_existing_cache(cache_path: Path, overwrite: bool) -> None:
    if not cache_path.exists():
        return
    if not overwrite:
        raise _cache_exists_error(cache_path)
    logger.warning("Removing existing AdaLN cache before regeneration with --overwrite: {}", cache_path)
    shutil.rmtree(cache_path)


def build_persistent_adaln_cache(config, *, overwrite: bool = False) -> Path:
    """Build the cache in this process for later inference processes to load."""
    cache_path, spec = resolve_adaln_cache(config)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    _remove_existing_cache(cache_path, overwrite)
    logger.info("Building MiniMax-H3 AdaLN cache on {}: {}", AI_DEVICE, cache_path)

    # Generate and validate in a temporary directory, then publish the cache.
    with tempfile.TemporaryDirectory(prefix=".building-", dir=cache_path.parent) as stage:
        stage_path = Path(stage)
        checkpoint = _CheckpointTensors(checkpoint_files(config["dit_original_ckpt"]), cache_plan(config).checkpoint_layout)
        if config.get("hybrid_checkpoint") and "time_embedder.linear_1.weight" not in checkpoint.locations:
            source_path = Path(config["model_path"]) / config["hybrid_checkpoint"]
            tables = build_pruned_h3_cache_tables(spec, source_path)
        else:
            tables = build_cache_tables(spec, checkpoint)
        save_file(tables, stage_path / "adaln_cache.safetensors")
        with (stage_path / "manifest.json").open("w", encoding="utf-8") as handle:
            json.dump(spec, handle, ensure_ascii=False, indent=2, sort_keys=True)
        if not _validate_cache(stage_path, spec):
            raise RuntimeError(f"MiniMax-H3 AdaLN cache validation failed: {cache_path}")
        _remove_existing_cache(cache_path, overwrite)
        os.replace(stage_path, cache_path)

    logger.info("MiniMax-H3 AdaLN cache is ready: {}", cache_path)
    return cache_path
