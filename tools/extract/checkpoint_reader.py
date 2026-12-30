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

"""Index one model component on CPU and read selected tensors on demand."""

import json
from collections.abc import Mapping
from pathlib import Path

import torch
from safetensors import safe_open
from tqdm import tqdm


def normalize_key(key):
    """Remove training/inference wrappers, preserving architecture module names."""
    prefixes = ("module.", "_orig_mod.", "_fsdp_wrapped_module.", "diffusion_model.", "transformer.", "model.")
    while key.startswith(prefixes):
        key = next(key[len(prefix) :] for prefix in prefixes if key.startswith(prefix))
    if any(part in key for part in ("lora_", ".lora.", ".base_layer.", "base_model.model.")):
        raise ValueError("Expected full student weights, found an adapter checkpoint. Merge the trained adapter into its base before exporting/extracting.")
    return key


def _load_pt(path, distributed=False):
    # RL rank files serialize DTensors; plain model_state.pt uses tensor-only loading.
    state = torch.load(path, map_location="cpu", weights_only=not distributed, mmap=True)
    if not isinstance(state, Mapping):
        raise ValueError(f"Expected a model state dict: {path}")
    while True:
        nested = next((state[key] for key in ("student_model", "student", "state_dict", "model") if isinstance(state.get(key), Mapping)), None)
        if nested is None:
            return state
        state = nested


class ModelWeights(Mapping):
    """Read one component lazily, memory-mapping PyTorch and RL rank files on CPU."""

    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        self.directory = self.path if self.path.is_dir() else self.path.parent
        self.entries = {}
        self.shapes = {}
        self.states = []
        print(f"Loading model inventory: {self.path}", flush=True)
        if (self.path / ".metadata").is_file():
            self.kind = "dcp"
            self._index_dcp()
        elif (self.path / "fsdp_config.json").is_file():
            self.kind = "rl_fsdp"
            self._open_rl()
        elif self.path.suffix in (".pt", ".pth", ".bin"):
            self.kind = "pytorch"
            self.states = [_load_pt(self.path)]
        else:
            self.kind = "safetensors"
            self._index_safetensors()
        if self.states:
            for key, tensor in self.states[0].items():
                if not isinstance(tensor, torch.Tensor):
                    raise ValueError(f"Expected a model tensor for {key} in {self.path}")
                self._add(key, key, tensor.shape)
        if not self.entries:
            raise ValueError(f"No full model tensors found: {self.path}")
        print(f"Successfully indexed {len(self)} tensors ({self.kind})", flush=True)

    def _add(self, key, entry, shape):
        name = normalize_key(key)
        if name in self.entries:
            raise ValueError(f"Duplicate normalized weight: {name}")
        self.entries[name] = entry
        self.shapes[name] = tuple(shape)

    def _index_safetensors(self):
        weight_map = None
        if self.path.is_dir():
            indices = sorted(self.path.glob("*.safetensors.index.json"))
            if len(indices) > 1:
                raise ValueError(f"Multiple weight indices; specify a transformer directory: {self.path}")
            weight_map = json.loads(indices[0].read_text())["weight_map"] if indices else None
            files = sorted({self.path / name for name in weight_map.values()}) if weight_map is not None else sorted(self.path.glob("*.safetensors"))
        else:
            files = [self.path]
        for file in tqdm(files, desc="Indexing weight files", unit="file"):
            with safe_open(str(file), framework="pt", device="cpu") as archive:
                for key in archive.keys():
                    if weight_map is not None and weight_map.get(key) != file.name:
                        raise ValueError(f"Weight index disagrees with shard: {key} in {file}")
                    self._add(key, (file, key), archive.get_slice(key).get_shape())
        if weight_map is not None and len(self.entries) != len(weight_map):
            missing = weight_map.keys() - {key for _, key in self.entries.values()}
            raise ValueError(f"Missing indexed weights: {sorted(missing)[:8]}")

    def _index_dcp(self):
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.metadata import TensorStorageMetadata

        self.reader = dcp.FileSystemReader(str(self.path))
        metadata = self.reader.read_metadata().state_dict_metadata
        prefix = "student_model." if any(key.startswith("student_model.") for key in metadata) else "model."
        for key, value in metadata.items():
            if key.startswith(prefix) and isinstance(value, TensorStorageMetadata):
                self._add(key[len(prefix) :], (key, value.properties.dtype), value.size)

    def _open_rl(self):
        config = json.loads((self.path / "fsdp_config.json").read_text())
        if config["FSDP_version"] != 2:
            raise ValueError("RL export requires an FSDP2 checkpoint")
        count = config["world_size"]
        for rank in tqdm(range(count), desc="Opening RL model ranks", unit="rank"):
            file = self.path / f"model_world_size_{count}_rank_{rank}.pt"
            state = _load_pt(file, distributed=True)
            if self.states and state.keys() != self.states[0].keys():
                raise ValueError(f"RL rank tensor keys disagree: {file}")
            self.states.append(state)

    def __len__(self):
        return len(self.entries)

    def __iter__(self):
        return iter(self.entries)

    def __contains__(self, key):
        return key in self.entries

    def __getitem__(self, key):
        if self.kind == "dcp":
            import torch.distributed.checkpoint as dcp

            # Each rank reads its own subset, independent of the reconstruction process group.
            name, dtype = self.entries[key]
            state = {name: torch.empty(self.shapes[key], dtype=dtype)}
            dcp.load(state, storage_reader=self.reader, no_dist=True)
            return state[name]
        if self.kind == "safetensors":
            file, original = self.entries[key]
            with safe_open(str(file), framework="pt", device="cpu") as archive:
                return archive.get_tensor(original)
        if self.kind == "pytorch":
            return self.states[0][self.entries[key]]
        return _reconstruct_ranks([state[self.entries[key]] for state in self.states])


def _reconstruct_ranks(values):
    """Reassemble FSDP2's one-dimensional Shard/Replicate layouts without a process group."""
    from torch.distributed.tensor import DTensor, Replicate, Shard

    first = values[0]
    if not isinstance(first, DTensor):
        if any(value.dtype != first.dtype or not torch.equal(first, value) for value in values[1:]):
            raise ValueError("Plain RL tensors must be identical full replicas, not ambiguous shards")
        return first
    mesh = first.device_mesh.mesh
    ranks = mesh.tolist()
    if mesh.ndim != 1 or sorted(ranks) != list(range(len(values))):
        raise ValueError("Only one-dimensional FSDP2 meshes covering all saved ranks are supported")
    placement = first.placements[0]
    if not isinstance(placement, (Shard, Replicate)):
        raise TypeError(f"Unsupported FSDP placement: {placement}")
    if any(
        not isinstance(value, DTensor) or value.shape != first.shape or value.dtype != first.dtype or value.placements != first.placements or not torch.equal(value.device_mesh.mesh, mesh)
        for value in values[1:]
    ):
        raise ValueError("RL tensor shapes, dtypes, meshes or placements disagree")
    local = [values[rank].to_local() for rank in ranks]
    if isinstance(placement, Replicate):
        if local[0].shape != first.shape or any(not torch.equal(value, local[0]) for value in local[1:]):
            raise ValueError("RL replicated tensors disagree")
        return local[0]
    tensor = torch.cat(local, dim=placement.dim)
    if tensor.shape != first.shape:
        raise ValueError(f"Reassembled RL tensor shape {tensor.shape} differs from {first.shape}")
    return tensor
