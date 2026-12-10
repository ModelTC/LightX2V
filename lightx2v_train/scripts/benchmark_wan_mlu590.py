#!/usr/bin/env python3
"""Compare offline-cache Wan2.1-1.3B training on eight MLU590 cards.

Measure intervals between successive rank 0 step-completion logs after five warmup steps.
"""

import argparse
import csv
import json
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

TRAIN = Path(__file__).resolve().parents[1]
MODES = ("lora", "full")
VARIANTS = ("baseline", "fusion", "gc", "residency", "combined")
WAN_BLOCKS = 30
STEP = re.compile(r"^(?P<time>[\d :.-]+) \| .* \| rank=0 \| .*\[train\] iter=(?P<step>\d+)/\d+ loss=(?P<loss>\S+)")


def config_for(mode, variant, args, case):
    source = TRAIN / "configs" / "train" / "flow" / f"wan2_1_t2v_1_3b_{mode}.yaml"
    config = yaml.safe_load(source.read_text())
    config["model"].update(
        pretrained_model_name_or_path=str(args.model),
        load_vae=False,
        load_text_encoder=False,
    )
    config["distributed"]["backend"] = "auto"
    fsdp = config["distributed"]["fsdp2"]
    fsdp.update(enabled=True, size=8, sharded_load=True)
    fsdp["reshard_after_forward"].update(root_reshard=False, block_reshard=True, keep_unsharded_blocks=[])
    if variant in ("residency", "combined"):
        fsdp["reshard_after_forward"]["keep_unsharded_blocks"] = list(range(WAN_BLOCKS - args.resident_tail, WAN_BLOCKS))
    config["data"] = {
        "train": {
            "name": "cache_dataset",
            "data_path": [str(args.cache)],
            "prompt_dropout_rate": 0.1,
            "shuffle": True,
            "drop_last": True,
            "num_workers": 2,
            "persistent_workers": True,
            "prefetch_factor": 2,
            "pin_memory": True,
        }
    }
    training = config["training"]
    training.update(
        max_train_iters=args.steps,
        gradient_accumulation_iters=1,
        gradient_checkpointing=True,
        save_every_iters=None,
        output_dir=str(case),
    )
    if variant in ("gc", "combined"):
        if args.gc_policy == "attention":
            training["gradient_checkpointing_save_attention_blocks"] = {"start": 0, "end": WAN_BLOCKS}
        else:
            training["gradient_checkpointing_blocks"] = {"start": 0, "end": args.gc_prefix}
    config["inference"] = {"method": "none", "infer_every_iters": None}
    config["logging"].update(train_log_every_iters=1, file_name="train.log")
    config["runtime"] = {
        "seed": 42,
        "ops": {
            "fusion": {"mlu": args.fusion_op if variant in ("fusion", "combined") else [], "metax": []},
        },
    }
    return config


def summarize(case, mode, variant, steps):
    rows = []
    previous = None
    for line in (case / "train.log").read_text().splitlines():
        match = STEP.match(line)
        if not match:
            continue
        timestamp = datetime.fromisoformat(match["time"])
        elapsed = (timestamp - previous).total_seconds() if previous is not None else None
        rows.append((int(match["step"]), match["time"], float(match["loss"]), elapsed))
        previous = timestamp
    with (case / "steps.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("step", "rank0_timestamp", "loss", "iter_seconds"))
        writer.writerows(rows)
    if [row[0] for row in rows] != list(range(1, steps + 1)):
        raise RuntimeError(f"{case}: got {len(rows)} logged steps; expected exactly {steps}")
    if any(not math.isfinite(row[2]) for row in rows):
        raise RuntimeError(f"{case}: non-finite loss")
    peaks = [json.loads((case / f"peak-rank-{rank}.json").read_text()) for rank in range(8)]
    elapsed = [row[3] for row in rows[5:]]
    if any(value <= 0 for value in elapsed):
        raise RuntimeError(f"{case}: nonpositive step timing")
    summary = {
        "rotary_active_ranks": sum(peak["rotary_active"] for peak in peaks),
        "flash_cache_active_ranks": sum(peak.get("flash_cache_active", False) for peak in peaks),
        "mode": mode,
        "variant": variant,
        "steps": steps,
        "measured_steps": len(elapsed),
        "mean_iter_seconds": statistics.mean(elapsed),
        "median_iter_seconds": statistics.median(elapsed),
        "max_allocated_gib": max(peak["allocated_bytes"] for peak in peaks) / 1024**3,
        "max_reserved_gib": max(peak["reserved_bytes"] for peak in peaks) / 1024**3,
        "final_loss": rows[-1][2],
    }
    (case / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def train_worker():
    import torch
    import torch_mlu  # noqa: F401

    sys.path.insert(0, str(TRAIN))
    from train import main

    sys.argv.pop(1)
    try:
        main()
    finally:
        if torch.mlu.is_initialized():
            adapter = sys.modules.get("lightx2v_train.runtime.ops.fusion.mlu.models.wan_t2v")
            native_wan = sys.modules.get("lightx2v_train.model_zoo.native.wan.modules.model")
            saved_attention = getattr(native_wan, "_log_saved_attention", None)
            dest = Path(os.environ["WAN_BENCH_CASE"]) / f"peak-rank-{os.environ['RANK']}.json"
            dest.write_text(
                json.dumps(
                    {
                        "allocated_bytes": torch.mlu.max_memory_allocated(),
                        "reserved_bytes": torch.mlu.max_memory_reserved(),
                        "rotary_active": getattr(adapter, "_rotary_usage_logged", False),
                        "flash_cache_active": bool(saved_attention and saved_attention.cache_info().currsize),
                    }
                )
                + "\n"
            )


def run(args, mode, variant):
    case = args.output_root / mode / variant
    case.mkdir(parents=True, exist_ok=False)
    config = case / "config.yaml"
    config.write_text(yaml.safe_dump(config_for(mode, variant, args, case), sort_keys=False))
    env = dict(os.environ)
    neuware = env.setdefault("NEUWARE_HOME", "/usr/local/neuware")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (f"{neuware}/lib64", f"{neuware}/lib", env.get("LD_LIBRARY_PATH"))))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(TRAIN), str(TRAIN.parent), env.get("PYTHONPATH"))))
    env.update(
        PLATFORM="cambricon_mlu",
        MLU_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        WAN_BENCH_CASE=str(case),
    )
    env.setdefault("PYTORCH_MLU_ALLOC_CONF", "expandable_segments:True")
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=8", str(Path(__file__).resolve()), "--worker", "--config", str(config)]
    (case / "command.txt").write_text(shlex.join(command) + "\n")
    recorded = (
        "NEUWARE_HOME",
        "LD_LIBRARY_PATH",
        "PYTHONPATH",
        "PLATFORM",
        "MLU_VISIBLE_DEVICES",
        "TORCH_DEVICE_BACKEND_AUTOLOAD",
        "TOKENIZERS_PARALLELISM",
        "OMP_NUM_THREADS",
        "PYTORCH_MLU_ALLOC_CONF",
        "WAN_BENCH_CASE",
    )
    (case / "environment.json").write_text(json.dumps({name: env[name] for name in recorded}, indent=2) + "\n")
    print(f"Starting {mode}/{variant}: {config}", flush=True)
    with (case / "launcher.log").open("w") as log:
        process = subprocess.run(command, cwd=TRAIN, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    (case / "exit_code").write_text(f"{process.returncode}\n")
    if process.returncode:
        print(f"Failed {mode}/{variant} with exit code {process.returncode}. See {case / 'launcher.log'}", flush=True)
        return False
    print(json.dumps(summarize(case, mode, variant, args.steps)), flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--output-root", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--model", default=Path("/data/models/Wan2.1-T2V-1.3B"), type=Path)
    parser.add_argument("--mode", choices=MODES, action="append")
    parser.add_argument("--variant", choices=VARIANTS, action="append")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--gc-policy", choices=("attention", "blocks"), default="attention")
    parser.add_argument("--gc-prefix", type=int, default=24, help="Number of GC blocks with --gc-policy blocks")
    parser.add_argument("--resident-tail", type=int, default=WAN_BLOCKS, help="Number of tail blocks keeping parameters after forward")
    parser.add_argument("--fusion-op", action="append", default=[])
    args = parser.parse_args()
    if not args.cache.is_file():
        parser.error(f"cache manifest does not exist: {args.cache}")
    if args.steps <= 5:
        parser.error("steps must exceed the five warmup steps")
    if not 0 <= args.gc_prefix <= WAN_BLOCKS or not 0 <= args.resident_tail <= WAN_BLOCKS:
        parser.error("GC prefix and resident tail must be between 0 and 30")
    variants = args.variant or VARIANTS
    if {"fusion", "combined"}.intersection(variants) and not args.fusion_op:
        parser.error("--fusion-op is required for fusion runs")
    all_passed = True
    for variant in variants:
        for mode in args.mode or MODES:
            all_passed = run(args, mode, variant) and all_passed
    return 0 if all_passed else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        train_worker()
    else:
        raise SystemExit(main())
