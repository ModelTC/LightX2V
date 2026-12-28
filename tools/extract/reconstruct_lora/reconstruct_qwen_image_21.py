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

"""Reconstruct a Qwen-Image 2.1 LoRA from native calibration traces, one unit at a time."""

import argparse
import json
import math
import os
import shutil
import sys
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from tqdm import tqdm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from lightx2v.utils.envs import DTYPE_MAP  # noqa: E402
from tools.extract.checkpoint_reader import ModelWeights  # noqa: E402
from tools.extract.lora_svd import check_output, check_rank_alpha, extract_layer, layer_factors, save_adapter, select_layers  # noqa: E402
from tools.extract.reconstruct_lora import qwen_image_21_units as qwen  # noqa: E402
from tools.extract.reconstruct_lora.fit_unit import fit_unit  # noqa: E402


@dataclass
class Config:
    source: str
    target: str
    calibration: str
    output: str
    work_dir: str
    layers: list[str]
    rank: int
    alpha: float
    dtype: str
    compute_dtype: str
    device: str
    temporal_mode: str
    qdrop_student_prob: float
    iterations: int
    temporal_iterations: int
    batch_size: int
    learning_rate: float
    gradient_clip: float
    checkpointing: bool
    seed: int
    initial_lora: str | None = None

    def __post_init__(self):
        output = Path(self.output)
        check_rank_alpha(self.rank, self.alpha)
        check_output(output)
        if not self.initial_lora:
            check_output(output.with_suffix(".svd.safetensors"))
        if self.temporal_mode not in ("sequential", "joint") or not 0 <= self.qdrop_student_prob <= 1:
            raise ValueError("Use temporal_mode sequential or joint and qdrop_student_prob in [0, 1]")
        if self.compute_dtype not in ("bf16", "fp32") or self.dtype not in ("bf16", "fp16", "fp32"):
            raise ValueError("Use bf16 or fp32 for compute_dtype and bf16, fp16 or fp32 for dtype")
        if not self.layers or min(self.iterations, self.temporal_iterations, self.batch_size, self.learning_rate, self.gradient_clip) <= 0:
            raise ValueError("Supply layers and positive iterations, batch size, learning rate and gradient clip")


def calibration_files(root):
    if root.is_file():
        return [root]
    manifest = root / "calibration_selection.json"
    if manifest.exists():
        selection = json.loads(manifest.read_text())
        if not selection["complete"]:
            raise ValueError(f"Incomplete trace collection: {root}")
        return [root / name for name in selection["files"]]
    return sorted(root.glob("*.pt"))


def load_record(path):
    return torch.load(path, map_location="cpu", weights_only=True)


class CachedSamples:
    def __init__(self, paths, device, dtype):
        self.paths, self.device, self.dtype = paths, device, dtype

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        return qwen.move(load_record(self.paths[index]), self.device, self.dtype)


def load_initial(config, source, selected):
    factors = load_file(config.initial_lora)
    expected = {}
    for name in selected:
        rows, columns = source.shapes[f"{name}.weight"]
        rank = min(config.rank, rows, columns)
        expected[f"{name}.lora_down.weight"] = (rank, columns)
        expected[f"{name}.lora_up.weight"] = (rows, rank)
        expected[f"{name}.alpha"] = ()
    if factors.keys() != expected.keys():
        raise ValueError("Initial LoRA must contain exactly the selected layers and their alpha scalars")
    for key, value in factors.items():
        if value.shape != expected[key] or not torch.isfinite(value).all():
            raise ValueError(f"Invalid initial LoRA tensor: {key}, expected shape {expected[key]}")
        if key.endswith(".alpha") and not math.isclose(float(value), config.alpha, rel_tol=1e-6):
            raise ValueError(f"Initial LoRA alpha differs from config: {key}")
    return factors


class Reconstruction:
    def __init__(self, config, device):
        self.config = config
        self.device = device
        self.dtype = DTYPE_MAP[config.compute_dtype]
        self.rank, self.world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
        if config.batch_size % self.world:
            raise ValueError(f"Global batch_size must be divisible by WORLD_SIZE={self.world}")
        self.accumulation = config.batch_size // self.world
        self.source, self.target = ModelWeights(config.source), ModelWeights(config.target)
        self.model = qwen.load_template(self.source, self.target)
        modules = [name for name, layer in self.model.named_modules() if isinstance(layer, torch.nn.Linear)]
        self.selected = select_layers(modules, config.layers)

        run = [uuid.uuid4().hex if self.rank == 0 else None]
        if self.world > 1:
            dist.broadcast_object_list(run, src=0)
        self.work = Path(config.work_dir) / run[0]
        self.local = self.work / f"rank_{self.rank}"
        self.local.mkdir(parents=True)
        if self.rank == 0:
            (self.work / "config.json").write_text(json.dumps(asdict(config), indent=2))
            print(f"Run directory: {self.work}\nLayers: {len(self.selected)}, ranks: {self.world}, accumulation: {self.accumulation}", flush=True)

    def progress(self, items, description):
        return tqdm(items, desc=description, disable=self.rank != 0)

    def initialize(self):
        config = self.config
        if config.initial_lora:
            return load_initial(config, self.source, self.selected)
        local = {}
        for index in self.progress(range(self.rank, len(self.selected), self.world), "SVD initialization"):
            name = self.selected[index]
            weights = extract_layer(self.source, self.target, name, config.rank, config.alpha, self.device)
            if not weights:
                # A zero product with a nonzero down factor lets the first step update up.
                rows, columns = self.source.shapes[f"{name}.weight"]
                rank = min(config.rank, rows, columns)
                generator = torch.Generator().manual_seed(config.seed + index)
                down = torch.randn(rank, columns, generator=generator) / math.sqrt(columns)
                weights = layer_factors(name, torch.zeros(rows, rank), down, config.alpha)
            local.update(weights)
        baseline = Path(config.output).with_suffix(".svd.safetensors")
        if self.rank != 0:
            save_file(local, self.local / "initial.safetensors")
        if self.world > 1:
            dist.barrier()

        if self.rank == 0:
            for rank in range(1, self.world):
                local.update(load_file(self.work / f"rank_{rank}/initial.safetensors"))
            # Start every rank from the same rounded factors as the saved baseline.
            local = save_adapter(baseline, local, DTYPE_MAP[config.dtype])
        if self.world > 1:
            dist.barrier()
        return local if self.rank == 0 else load_file(baseline)

    def prepare_calibration(self):
        files = calibration_files(Path(self.config.calibration))
        folder = self.local / "calibration"
        folder.mkdir()
        paths, times, traces = [], set(), []
        total = 0
        for path in self.progress(files, "Preparing calibration"):
            trace = load_record(path)
            for raw in qwen.trace_records(trace, self.dtype):
                times.add(raw["timestep"].item())
                if total % self.world == self.rank:
                    output = folder / f"{total:08d}.pt"
                    torch.save(qwen.prepare_record(raw, self.model), output)
                    paths.append(output)
                total += 1
            traces.append({"path": str(path.resolve()), "model_path": trace.get("model_path"), "records": len(trace["steps"])})
        if total < self.world:
            raise ValueError(f"Need at least {self.world} calibration samples, got {total}")
        # Keep equal training populations. Mark duplicates so evaluation counts each sample once.
        remainder = total % self.world
        if remainder:
            dist.barrier()
            if self.rank >= remainder:
                donor = self.rank - remainder
                record = load_record(self.work / f"rank_{donor}/calibration/{donor:08d}.pt")
                output = folder / f"{total + donor:08d}.pt"
                torch.save({**record, "padding": True}, output)
                paths.append(output)
            dist.barrier()
        if self.rank == 0:
            summary = {"samples": total, "training_samples": len(paths) * self.world, "timesteps": sorted(times), "traces": traces}
            (self.work / "calibration.json").write_text(json.dumps(summary, indent=2))
        return paths, sorted(times | {0.0})

    def fit(self, stage, unit, samples, iterations, student_prob=1.0):
        result = fit_unit(
            unit,
            samples,
            steps=self.progress(range(iterations), stage),
            learning_rate=self.config.learning_rate,
            gradient_clip=self.config.gradient_clip,
            accumulation=self.accumulation,
            seed=self.config.seed + self.rank,
            student_prob=student_prob,
        )
        if result is None:
            return
        qwen.update_factors(unit, self.factors)
        if self.rank == 0:
            with (self.work / "metrics.jsonl").open("a") as file:
                file.write(json.dumps({"stage": stage, "iterations": iterations, **result}) + "\n")
            print(f"{stage}: MSE {result['initial_mse']:.6g} -> {result['retained_mse']:.6g}, accepted={result['accepted']}", flush=True)

    def fit_temporal(self, times):
        teacher = qwen.build_unit("temporal", self.model, self.target, self.device, self.dtype)
        samples = []
        with torch.no_grad():
            for time in times:
                record = {"timestep": torch.tensor([time], device=self.device, dtype=self.dtype)}
                samples.append({**record, "teacher": teacher(record)})
        del teacher

        if self.config.temporal_mode == "joint":
            stages = [("temporal_joint", qwen.TEMPORAL_LAYERS, ("modulation", "scale"))]
        else:
            outputs = ("first", "embedding", "modulation", "scale")
            stages = [(f"temporal_{i}", (name,), (key,)) for i, (name, key) in enumerate(zip(qwen.TEMPORAL_LAYERS, outputs, strict=True))]
        for stage, layers, outputs in stages:
            active = set(layers).intersection(self.selected)
            if active:
                unit = qwen.build_unit("temporal", self.model, self.source, self.device, self.dtype, self.factors, active)
                unit.loss_outputs = outputs
                self.fit(stage, unit, samples, self.config.temporal_iterations)
                del unit

        # Text and reference tokens consume the separate t=0 row on both paths.
        temporal = {}
        with torch.no_grad():
            for label, weights, factors in (("teacher", self.target, None), ("student", self.source, self.factors)):
                unit = qwen.build_unit("temporal", self.model, weights, self.device, self.dtype, factors)
                for time in times:
                    values = unit({"timestep": torch.tensor([time, 0.0], device=self.device, dtype=self.dtype)})
                    temporal[label, time] = {key: values[key].cpu() for key in ("modulation", "scale")}
                del unit
        return temporal

    @torch.no_grad()
    def teacher_cache(self, kind, index, paths, folder, student_prob):
        teacher = qwen.build_unit(kind, self.model, self.target, self.device, self.dtype, block_index=index)
        training = []
        for path in self.progress(paths, f"{folder.name}: teacher"):
            record = load_record(path)
            if kind == "input":
                record["y"] = teacher(qwen.move(record, self.device, self.dtype)).cpu()
            else:
                time = record["timestep"].item()
                student_x = record.pop("student_x")
                teacher_x = record.pop("teacher_x")
                inputs = {**record, "x": teacher_x, **self.temporal["teacher", time]}
                record["y"] = teacher(qwen.move(inputs, self.device, self.dtype)).cpu()
                record.update(self.temporal["student", time], x=student_x)
                if student_prob < 1:
                    record["teacher_input_x"] = teacher_x
            output = folder / path.name
            torch.save(record, output)
            training.append(output)
        return training

    @torch.no_grad()
    def propagate(self, unit, paths, stage):
        # Propagate the retained student, even through units with no trainable layers.
        for path in self.progress(paths, f"{stage}: student"):
            record = load_record(path)
            teacher = record.pop("y")
            record.pop("teacher_input_x", None)
            student = unit(qwen.move(record, self.device, self.dtype)).cpu()
            context = {key: record[key] for key in ("timestep", "target_token_mask", "key_valid", "rotary_emb", "segments")}
            torch.save({**context, "teacher_x": teacher, "student_x": student, "padding": record.get("padding", False)}, path)

    def fit_stage(self, kind, paths, index=None):
        stage = f"block_{index:02d}" if kind == "block" else kind
        folder = self.local / stage
        folder.mkdir()
        student_prob = 1.0 if kind == "input" else self.config.qdrop_student_prob
        training = self.teacher_cache(kind, index, paths, folder, student_prob)
        shutil.rmtree(paths[0].parent)
        unit = qwen.build_unit(kind, self.model, self.source, self.device, self.dtype, factors=self.factors, active=self.selected, block_index=index)
        if kind == "block":
            unit.checkpointing = self.config.checkpointing
        self.fit(stage, unit, CachedSamples(training, self.device, self.dtype), self.config.iterations, student_prob)
        if kind != "output":
            self.propagate(unit, training, stage)
        return training

    def run(self):
        paths, times = self.prepare_calibration()
        self.factors = self.initialize()
        self.temporal = self.fit_temporal(times)
        paths = self.fit_stage("input", paths)
        for index in range(len(self.model.transformer_blocks)):
            paths = self.fit_stage("block", paths, index)
        if "proj_out" in self.selected:
            self.fit_stage("output", paths)
        if self.rank == 0:
            save_adapter(Path(self.config.output), self.factors, DTYPE_MAP[self.config.dtype])


def reconstruct(config):
    device = torch.device(config.device)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", device.index or 0)))
        torch.cuda.set_device(device)
        if config.compute_dtype == "bf16" and not torch.cuda.is_bf16_supported():
            raise ValueError("This GPU does not support BF16. Use compute_dtype=fp32")
    torch.manual_seed(config.seed)
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        job = Reconstruction(config, device)
        try:
            job.run()
        finally:
            shutil.rmtree(job.local)
    finally:
        if distributed:
            dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Reconstruction JSON, see qwen_image_21_reconstruction.json")
    args = parser.parse_args()
    reconstruct(Config(**json.loads(args.config.read_text())))
