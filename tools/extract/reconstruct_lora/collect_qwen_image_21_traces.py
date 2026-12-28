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

"""Collect pre-denoising Qwen-Image 2.1 latents and conditioning for LoRA reconstruction."""

import argparse
import json
import os
import random
import sys
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

TASKS = ("t2i", "i2i_single", "i2i_multi")


def load_inference_config(path, model_path):
    """Pass saved target sampling nodes to the unmodified native scheduler."""
    config = json.loads(path.read_text())
    if config.get("enable_cfg") or config.get("parallel"):
        raise ValueError("Collection requires enable_cfg=false and parallel=false")
    config.update(model_path=str(model_path.resolve()), model_cls="qwen_image_21")
    scheduler = config.get("scheduler_config") or {}
    scheduler_path = model_path / "scheduler/scheduler_config.json"
    if not scheduler and scheduler_path.is_file():
        scheduler = json.loads(scheduler_path.read_text())
        config["scheduler_config"] = scheduler
    if config.get("sigmas") is not None or scheduler.get("use_dynamic_shifting") is not False:
        return config
    index_path = model_path / "model_index.json"
    sigmas = json.loads(index_path.read_text()).get("sample_sigmas") if index_path.is_file() else None
    if sigmas is not None:
        # Saved nodes already include the scheduler shift.
        config.update(sigmas=sigmas, do_time_shift=False)
    return config


def select_requests(manifest, counts, seed):
    records = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    pools = {task: [] for task in TASKS}
    for index, record in enumerate(records):
        group = TASKS[min(2, len(record.get("source_images", [])))]
        pools[group].append(index)
    generator = random.Random(seed)
    jobs = []
    for group, count in counts.items():
        if count > len(pools[group]):
            raise ValueError(f"Requested {count} {group} samples, found {len(pools[group])}")
        for index in generator.sample(pools[group], count):
            record = records[index]
            height, width = record["target_height"], record["target_width"]
            if min(height, width) < 32 or height % 32 or width % 32:
                raise ValueError(f"Sample {index} has an invalid output size: {height}x{width}")
            refs = []
            for source in record.get("source_images", []):
                path = manifest.parent / Path(source).expanduser()
                if not path.is_file():
                    raise FileNotFoundError(f"Sample {index}: missing reference {path}")
                refs.append(str(path))
            request = {"task": "i2i" if refs else "t2i", "prompt": record["prompt"], "size": [height, width], "seed": seed + index}
            if refs:
                request["image_path"] = refs
            jobs.append({"index": index, "file": f"{index:05d}_{group}.pt", "request": request})
    return sorted(jobs, key=lambda job: job["index"])


def capture(pipe, job):
    """Capture native inputs before each denoising step. Restore hooks even on failure."""
    runner = pipe.runner
    scheduler = runner.scheduler
    encode = runner.run_text_encoder
    infer = runner.model.infer
    condition, steps = {}, []
    trace = {
        "format_version": 1,
        "collection_dtype": os.environ["DTYPE"].lower(),
        "condition": condition,
        "steps": steps,
        "seed": job["request"]["seed"],
        "model_path": runner.config["model_path"],
    }

    def encode_with_shapes(images, shapes):
        condition["source_img_shapes"] = [tuple(map(int, shape)) for shape in shapes[:-1]]
        return encode(images, shapes)

    def infer_with_trace(inputs):
        if not steps:
            trace["height"], trace["width"] = map(int, runner.input_info.size)
            trace["timesteps"] = scheduler.timesteps.detach().to("cpu", copy=True)
            condition["prompt_embed"] = inputs["cond"]["prompt_embeds"].detach().cpu().unsqueeze(0)
            condition["image_pad_mask"] = inputs["cond"]["image_mask"].cpu().bool().unsqueeze(0)
            if inputs["image_latents"] is not None:
                condition["source_latents"] = inputs["image_latents"].detach().cpu().unsqueeze(0)
        steps.append({"step_index": scheduler.step_index, "latents": scheduler.latents.detach().to("cpu", copy=True)})
        return infer(inputs)

    with patch.object(runner, "run_text_encoder", encode_with_shapes), patch.object(runner.model, "infer", infer_with_trace):
        pipe.generate(**job["request"])
    if not steps or len(steps) != len(trace["timesteps"]):
        raise RuntimeError(f"Incomplete denoising trace for sample {job['index']}")
    return trace


def collection_plan(args, world):
    for component in ("transformer", "text_encoder", "processor", "vae", "scheduler"):
        if not (args.model_path / component).is_dir():
            raise ValueError(f"Missing target pipeline component: {args.model_path / component}")
    config = load_inference_config(args.config, args.model_path)
    counts = dict(zip(TASKS, args.counts, strict=True))
    jobs = select_requests(args.manifest.resolve(), counts, args.seed)
    print(f"{len(jobs)} requests, {len(jobs) * config['infer_steps']} samples across {world} workers. Sigmas: {config.get('sigmas')}", flush=True)
    return {
        "complete": False,
        "manifest": str(args.manifest.resolve()),
        "counts": counts,
        "seed": args.seed,
        "world_size": world,
        "config": config,
        "files": [job["file"] for job in jobs],
        "jobs": jobs,
    }


def write_selection(output, selection):
    temporary = output / "selection.tmp"
    temporary.write_text(json.dumps(selection, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(output / "calibration_selection.json")


def collect(args):
    rank = 0
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1:
        local_rank = int(os.environ["LOCAL_RANK"])
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = visible.split(",")[local_rank].strip() if visible else str(local_rank)
        import torch.distributed as dist

        # Coordinate through the launcher's store without attaching native inference to a process group.
        store, rank, world = next(dist.rendezvous("env://", timeout=timedelta(hours=24)))
    os.environ.update(RANK="0", LOCAL_RANK="0", WORLD_SIZE="1", LOCAL_WORLD_SIZE="1", DTYPE="BF16")
    if rank == 0:
        selection = collection_plan(args, world)
        args.output.mkdir(parents=True)
        write_selection(args.output, selection)
        if world > 1:
            store.set("plan_ready", "1")
    else:
        store.wait(["plan_ready"])
        selection = json.loads((args.output / "calibration_selection.json").read_text())

    jobs = selection["jobs"][rank::world]
    if jobs:
        import torch

        from lightx2v.pipeline import LightX2VPipeline

        with LightX2VPipeline(selection["config"]) as pipe:
            for job in jobs:
                trace = capture(pipe, job)
                torch.save(trace, args.output / job["file"])
                print(f"Rank {rank}: saved {job['file']}", flush=True)

    if rank != 0:
        store.set(f"traces_done_{rank}", "1")
        return
    if world > 1:
        store.wait([f"traces_done_{i}" for i in range(1, world)], timedelta(hours=24))
        if any(not (args.output / name).is_file() for name in selection["files"]):
            raise RuntimeError("Missing traces. All workers must share the output directory")
    write_selection(args.output, {**selection, "complete": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", required=True, type=Path, help="Full target inference pipeline")
    parser.add_argument("--manifest", required=True, type=Path, help="Training request JSONL")
    parser.add_argument("--output", required=True, type=Path, help="New directory shared by all workers")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("qwen_image_21_calibration.json"))
    parser.add_argument("--counts", type=int, nargs=3, required=True, metavar=("T2I", "SINGLE", "MULTI"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry_run", action="store_true", help="Check startup config and request selection without loading weights or writing files")
    args = parser.parse_args()
    if min(args.counts) < 0 or not sum(args.counts) or args.seed < 0:
        parser.error("Use nonnegative counts and seed, with at least one request")
    if args.dry_run:
        from lightx2v.models.runners.config import build_startup_config

        selection = collection_plan(args, int(os.environ.get("WORLD_SIZE", "1")))
        config = build_startup_config(selection["config"], configure_runtime=False)
        # A dry run stops before the native scheduler validates its sampling nodes.
        sigmas = config.get("sigmas")
        if sigmas is not None and (len(sigmas) != config["infer_steps"] or any(not 0 < value <= 1 for value in sigmas) or any(left <= right for left, right in zip(sigmas, sigmas[1:]))):
            raise ValueError("Expected infer_steps strictly decreasing sigmas in (0, 1]")
        print(json.dumps(selection["jobs"][:3], ensure_ascii=False, indent=2))
    else:
        collect(args)


if __name__ == "__main__":
    main()
