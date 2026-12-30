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

"""Export a training or RL student as a standalone, sharded transformer on CPU."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file
from tqdm import tqdm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from lightx2v.utils.envs import DTYPE_MAP  # noqa: E402
from tools.extract.checkpoint_reader import ModelWeights  # noqa: E402


def write_shards(folder, tensors, max_shard_size):
    """Stream complete tensors into HF shards. The final filenames need the shard count."""
    pending, size, total, shards = {}, 0, 0, []

    def flush():
        path = folder / f"part-{len(shards) + 1:05d}.safetensors"
        save_file(pending, path, metadata={"format": "pt"})
        shards.append((path, list(pending)))
        pending.clear()

    for key, tensor in tensors:
        if pending and size + tensor.nbytes > max_shard_size:
            flush()
            size = 0
        pending[key] = tensor
        size += tensor.nbytes
        total += tensor.nbytes
    flush()

    weight_map = {}
    for index, (path, keys) in enumerate(shards, 1):
        name = "diffusion_pytorch_model.safetensors" if len(shards) == 1 else f"diffusion_pytorch_model-{index:05d}-of-{len(shards):05d}.safetensors"
        path.rename(folder / name)
        weight_map.update(dict.fromkeys(keys, name))
    index_data = {"metadata": {"total_size": total}, "weight_map": weight_map}
    (folder / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps(index_data, indent=2) + "\n")
    return len(shards), total


def export_student_weights(checkpoint, output, base_model=None, dtype="preserve", max_shard_size=2 * 1024**3, fill_missing_from_base=False):
    """Write a standalone transformer directory with normalized keys and a shard index."""
    output = Path(output).expanduser().absolute()
    if os.path.lexists(output):
        raise FileExistsError(output)
    if max_shard_size <= 0:
        raise ValueError("max_shard_size must be positive")
    output_dtype = None if dtype == "preserve" else DTYPE_MAP[dtype]
    student = ModelWeights(checkpoint)
    base = ModelWeights(base_model) if base_model else None
    config_candidates = [student.directory / "config.json", student.path / "huggingface/config.json"]
    missing = set()
    if base is not None:
        config_candidates.append(base.directory / "config.json")
        missing = base.keys() - student.keys()
        extra = student.keys() - base.keys()
        mismatches = [key for key in student.keys() & base.keys() if student.shapes[key] != base.shapes[key]]
        if extra or mismatches or (missing and not fill_missing_from_base):
            raise ValueError(
                f"Student/base schema mismatch: missing={sorted(missing)[:8]}, extra={sorted(extra)[:8]}, shapes={mismatches[:8]}. Use --fill_missing_from_base only for intentionally frozen parameters omitted by DCP."
            )
    elif fill_missing_from_base:
        raise ValueError("--fill_missing_from_base requires --base_model")
    if missing:
        print(f"Filling {len(missing)} missing frozen tensors from base: {sorted(missing)}", flush=True)
    config_path = next((path for path in config_candidates if path.is_file()), None)
    if config_path is None:
        raise ValueError("No transformer config.json found; supply --base_model with the matching model directory")

    keys = sorted(student.keys() | missing)

    def tensors():
        for key in tqdm(keys, desc="Exporting student weights", unit="tensor"):
            value = base[key] if key in missing else student[key]
            # A shard needs independent storage even when the input has tied weights.
            target_dtype = output_dtype if output_dtype and value.is_floating_point() else value.dtype
            tensor = value.to(dtype=target_dtype, copy=True, memory_format=torch.contiguous_format)
            if tensor.is_floating_point() and not torch.isfinite(tensor).all():
                raise ValueError(f"Non-finite exported weight: {key}")
            yield key, tensor

    config = json.loads(config_path.read_text())
    if output_dtype is not None:
        config["torch_dtype"] = str(output_dtype).split(".")[-1]
    manifest = {
        "checkpoint": str(student.path),
        "base_model": str(base.path) if base is not None else None,
        "tensor_count": len(keys),
        "dtype": dtype,
        "filled_from_base": sorted(missing),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        staging = Path(folder) / output.name
        staging.mkdir()
        count, total = write_shards(staging, tensors(), max_shard_size)
        (staging / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        (staging / "export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staging.rename(output)
    print(f"Student export completed: {output} ({len(keys)} tensors, {count} shards, {total / 1024**3:.3f} GiB)", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Student DCP directory, RL actor directory or full component weights")
    parser.add_argument("--base_model", help="Matching base transformer, for config and schema validation")
    parser.add_argument("--output", required=True, help="New standalone transformer directory")
    parser.add_argument("--dtype", default="preserve", choices=["preserve", "bf16", "fp16", "fp32"])
    parser.add_argument("--max_shard_size_gb", type=float, default=2.0)
    parser.add_argument("--fill_missing_from_base", action="store_true", help="Explicitly restore frozen parameters omitted by DCP from --base_model")
    args = parser.parse_args()
    export_student_weights(args.checkpoint, args.output, args.base_model, args.dtype, int(args.max_shard_size_gb * 1024**3), args.fill_missing_from_base)


if __name__ == "__main__":
    main()
