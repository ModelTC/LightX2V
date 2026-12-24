#!/usr/bin/env python3
"""Run SDXL Base 1.0 on 128 distinct GenEval validation prompts across two nodes."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
MODEL = REPO / "lightx2v_rl/models/stable-diffusion-xl-base-1.0"
VALIDATION = REPO / "lightx2v_rl/data/diffusionart_geneval/val.jsonl"
OUTPUT = REPO / "lightx2v_rl/outputs/sdxl_base_1_0_geneval_val128"
SAMPLE_COUNT = 128
GPU_COUNT = 8
SETTINGS = {
    "model": "stabilityai/stable-diffusion-xl-base-1.0",
    "revision": "462165984030d82259a11f4367a4eed129e94a7b",
    "variant": "fp16",
    "width": 1024,
    "height": 1024,
    "num_inference_steps": 50,
    "guidance_scale": 5.0,
}


def plan():
    """Select the first occurrence of each prompt in the pinned validation manifest."""
    records = []
    seen = set()
    with VALIDATION.open(encoding="utf-8") as source:
        for row_index, line in enumerate(line for line in source if line.strip()):
            row = json.loads(line)
            sample_id = row["id"]
            prompt = row["prompt"]
            metadata = row["metadata"]
            if sample_id != f"eval-{row_index:06d}" or row.get("task_type") != "t2i" or not prompt or metadata.get("prompt") != prompt or not metadata.get("tag"):
                raise ValueError(f"Invalid GenEval validation row {row_index + 1} in {VALIDATION}")
            if prompt in seen:
                continue
            seen.add(prompt)
            index = len(records)
            records.append(
                {
                    "id": sample_id,
                    "prompt": prompt,
                    "metadata": metadata,
                    "image": f"images/{sample_id}.png",
                    "seed": 42 + index,
                    "node_rank": index // (SAMPLE_COUNT // 2),
                    "gpu_rank": index % GPU_COUNT,
                    **SETTINGS,
                }
            )
            if len(records) == SAMPLE_COUNT:
                break
    if len(records) != SAMPLE_COUNT:
        raise ValueError(f"Expected at least {SAMPLE_COUNT} distinct GenEval prompts in {VALIDATION}")
    return records


def prepare_output(output):
    output.mkdir(parents=True, exist_ok=True)
    (output / "images").mkdir(exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)
    manifest = output / "manifest.jsonl"
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in plan())
    with (output / ".manifest.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if manifest.exists():
            if manifest.read_text(encoding="utf-8") != content:
                raise ValueError(f"Validation data or settings changed. Choose a new --output-dir: {output}")
        else:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", prefix=".manifest-", dir=output, delete=False) as temporary:
                temporary.write(content)
            Path(temporary.name).replace(manifest)


def check_png(path):
    from PIL import Image

    with Image.open(path) as image:
        if image.format != "PNG" or image.mode != "RGB" or image.size != (1024, 1024):
            raise ValueError(f"Expected a 1024×1024 RGB PNG at {path}")
        image.load()


def infer(output, node, gpu):
    import torch
    from diffusers import StableDiffusionXLPipeline

    torch.set_num_threads(2)
    device = torch.device("cuda", gpu)
    torch.cuda.set_device(device)
    with (output / "manifest.jsonl").open(encoding="utf-8") as manifest:
        rows = [row for row in map(json.loads, manifest) if row["node_rank"] == node and row["gpu_rank"] == gpu]
    if len(rows) != SAMPLE_COUNT // (2 * GPU_COUNT):
        raise ValueError(f"Unexpected sample count for node {node} GPU {gpu}: {len(rows)}")
    with (output / "logs" / f"node{node}-gpu{gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = []
        for row in rows:
            image = output / row["image"]
            if image.is_file():
                check_png(image)
            else:
                pending.append(row)
        if not pending:
            print(f"Node {node} GPU {gpu}: {len(rows)}/{len(rows)} already verified", flush=True)
            return
        pipe = StableDiffusionXLPipeline.from_pretrained(
            str(MODEL),
            variant=SETTINGS["variant"],
            torch_dtype=torch.float16,
            use_safetensors=True,
            local_files_only=True,
        ).to(device)
        pipe.set_progress_bar_config(disable=True)
        for done, row in enumerate(pending, len(rows) - len(pending) + 1):
            image = pipe(
                prompt=row["prompt"],
                height=SETTINGS["height"],
                width=SETTINGS["width"],
                num_inference_steps=SETTINGS["num_inference_steps"],
                guidance_scale=SETTINGS["guidance_scale"],
                generator=torch.Generator(device=device).manual_seed(row["seed"]),
            ).images[0]
            final = output / row["image"]
            temporary = final.with_suffix(".png.tmp")
            image.save(temporary, format="PNG")
            check_png(temporary)
            temporary.replace(final)
            print(f"{done}/{len(rows)} {final.name}", flush=True)


def launch(output, node):
    import torch

    if torch.cuda.device_count() != GPU_COUNT:
        raise RuntimeError(f"Node {node} needs 8 visible GPUs. Found {torch.cuda.device_count()}.")
    if not (MODEL / "model_index.json").is_file():
        raise FileNotFoundError(f"SDXL Diffusers weights not found at {MODEL}")
    prepare_output(output)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2")
    workers = []
    try:
        for gpu in range(GPU_COUNT):
            path = output / "logs" / f"node{node}-gpu{gpu}.log"
            with path.open("a", encoding="utf-8") as log:
                cmd = [
                    sys.executable,
                    "-u",
                    __file__,
                    "--node-rank",
                    str(node),
                    "--output-dir",
                    str(output),
                    "--worker",
                    str(gpu),
                ]
                workers.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
        print(f"Node {node}: started 8 workers for 64 images. Logs: {output / 'logs'}", flush=True)
        failures = [gpu for gpu, worker in enumerate(workers) if worker.wait()]
        if failures:
            raise RuntimeError(f"Node {node} worker failures on GPUs {failures}. Check their logs and rerun.")
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
        for worker in workers:
            worker.wait()
    print(f"Node {node}: completed 64 images", flush=True)


def verify(output):
    records = plan()
    expected = {output / row["image"] for row in records}
    found = set((output / "images").glob("*.png"))
    if expected != found:
        raise ValueError(f"Found {len(found & expected)}/{SAMPLE_COUNT} expected PNGs and {len(found - expected)} extras.")
    for path in expected:
        check_png(path)
    print(f"Verified 128 RGB PNGs at 1024×1024 in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--node-rank", type=int, choices=(0, 1), help="Run on exactly one of the two nodes")
    mode.add_argument("--verify", action="store_true", help="Verify 128 completed PNGs on either node")
    mode.add_argument("--check-plan", action="store_true", help="Check validation selection without using GPUs")
    parser.add_argument("--worker", type=int, choices=range(GPU_COUNT), help=argparse.SUPPRESS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT, help="Use the same shared directory on both nodes")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.check_plan:
        records = plan()
        print(f"{len(records)} distinct GenEval validation prompts at 1024×1024, 64 per node and 8 per GPU.")
    elif args.verify:
        verify(output)
    elif args.worker is not None:
        infer(output, args.node_rank, args.worker)
    else:
        launch(output, args.node_rank)


if __name__ == "__main__":
    main()
