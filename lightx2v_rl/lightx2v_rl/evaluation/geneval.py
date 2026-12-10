"""Generate benchmark images and delegate detection and scoring to official GenEval."""

import argparse
import fcntl
import json
import re
import subprocess
import sys
from pathlib import Path

from lightx2v_rl.paths import REPOSITORY_ROOT

DEFAULT_CHECKOUT = REPOSITORY_ROOT / "lightx2v_rl/models/rewards/geneval-src"
SAMPLE_NAME = re.compile(r"[0-9]+\.png")


def benchmark_prompts(checkout):
    path = checkout / "prompts/evaluation_metadata.jsonl"
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if not rows or any(not isinstance(row.get("prompt"), str) or not row.get("tag") for row in rows):
        raise ValueError(f"Invalid official GenEval metadata in {path}")
    return rows


def generate(args):
    import torch
    from diffusers import DiffusionPipeline

    rows = benchmark_prompts(args.checkout)
    stop = len(rows) if args.stop is None else args.stop
    if not 0 <= args.start < stop <= len(rows) or args.samples_per_prompt < 1:
        raise ValueError("Require a nonempty prompt range and a positive sample count.")
    options = json.loads(args.pipeline_kwargs)
    reserved = {"prompt", "prompt_embeds", "generator", "num_images_per_prompt", "output_type", "return_dict"}
    if not isinstance(options, dict) or options.keys() & reserved:
        raise ValueError("--pipeline-kwargs must be a JSON object with inference settings only.")
    args.images.mkdir(parents=True, exist_ok=True)
    recipe = {
        "model": str(args.model.resolve()),
        "lora": str(args.lora.resolve()) if args.lora else None,
        "seed": args.seed,
        "dtype": args.dtype,
        "samples_per_prompt": args.samples_per_prompt,
        "pipeline_kwargs": options,
    }
    # Exclusive create prevents parallel shards from silently mixing settings.
    recipe_path = args.images / "generation.json"
    lock_path = args.images / ".generation.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if recipe_path.is_file():
            if json.loads(recipe_path.read_text()) != recipe:
                raise ValueError(f"Generation settings differ from {recipe_path}")
        elif any(path.is_dir() and path.name.isdigit() for path in args.images.iterdir()):
            raise ValueError("Choose an empty image directory for this generation run.")
        else:
            recipe_path.write_text(json.dumps(recipe, indent=2) + "\n")
    placement = {"device_map": "balanced"} if args.balanced else {}
    pipeline = DiffusionPipeline.from_pretrained(args.model.resolve(), torch_dtype=getattr(torch, args.dtype), local_files_only=True, **placement)
    if args.lora:
        pipeline.load_lora_weights(str(args.lora.resolve()))
    if not args.balanced:
        pipeline.to(args.device)
    pipeline.set_progress_bar_config(disable=True)
    for index in range(args.start, stop):
        directory = args.images / f"{index:05d}"
        samples = directory / "samples"
        samples.mkdir(parents=True, exist_ok=True)
        meta = directory / "metadata.jsonl"
        if not meta.exists():
            meta.write_text(json.dumps(rows[index], ensure_ascii=False) + "\n", encoding="utf-8")
        elif json.loads(meta.read_text(encoding="utf-8")) != rows[index]:
            raise ValueError(f"GenEval metadata does not match official prompt {index}")
        for sample in range(args.samples_per_prompt):
            target = samples / f"{sample:04d}.png"
            if target.is_file():
                continue
            seed = (args.seed + index * args.samples_per_prompt + sample) % (2**63)
            image = pipeline(prompt=rows[index]["prompt"], generator=torch.Generator().manual_seed(seed), **options).images[0]
            temporary = target.with_suffix(".tmp")
            image.save(temporary, format="PNG")
            temporary.replace(target)
        print(f"GenEval prompt {index + 1}/{len(rows)}", flush=True)


def validate_images(images, prompts, samples_per_prompt, allow_partial):
    if samples_per_prompt < 1:
        raise ValueError("--samples-per-prompt must be positive.")
    seen = set()
    count = 0
    for directory in images.iterdir():
        if not directory.is_dir() or not directory.name.isdigit():
            continue
        index = int(directory.name)
        if index >= len(prompts) or index in seen:
            raise ValueError(f"Unexpected or duplicate GenEval prompt index: {directory.name}")
        if json.loads((directory / "metadata.jsonl").read_text(encoding="utf-8")) != prompts[index]:
            raise ValueError(f"GenEval metadata does not match official prompt {index}")
        samples = list((directory / "samples").iterdir())
        valid = [path for path in samples if path.is_file() and SAMPLE_NAME.fullmatch(path.name)]
        if any(path.is_file() and re.match(SAMPLE_NAME.pattern, path.name) for path in samples if path not in valid):
            raise ValueError(f"Invalid filename matched by the official evaluator in {directory / 'samples'}")
        if not valid or (not allow_partial and len(valid) != samples_per_prompt):
            raise ValueError(f"Unexpected sample count for GenEval prompt {index}: {len(valid)}")
        seen.add(index)
        count += len(valid)
    if not seen or (not allow_partial and len(seen) != len(prompts)):
        raise ValueError(f"Expected {len(prompts)} official prompt groups, found {len(seen)}.")
    return count


def evaluate(args):
    checkout = args.checkout.resolve()
    images = args.images.resolve()
    output = args.output.resolve()
    count = validate_images(images, benchmark_prompts(checkout), args.samples_per_prompt, args.allow_partial)
    output.parent.mkdir(parents=True, exist_ok=True)
    detector = checkout / "evaluation/evaluate_images.py"
    summary_script = checkout / "evaluation/summary_scores.py"
    command = [
        args.python,
        str(detector),
        str(images),
        "--outfile",
        str(output),
        "--model-path",
        str(args.detector.resolve()),
    ]
    if args.model_config:
        command.extend(("--model-config", str(args.model_config.resolve())))
    if args.clip_cache:
        # The official script does not expose OpenCLIP's cache_dir argument.
        script = (
            "import functools, open_clip, runpy, sys\n"
            "cache = sys.argv.pop(1)\n"
            "open_clip.create_model_and_transforms = functools.partial("
            "open_clip.create_model_and_transforms, cache_dir=cache)\n"
            "sys.argv.pop(0)\n"
            "runpy.run_path(sys.argv[0], run_name='__main__')\n"
        )
        command[1:1] = ["-c", script, str(args.clip_cache.resolve())]
    subprocess.run(command, cwd=checkout, check=True)
    with output.open(encoding="utf-8") as stream:
        if sum(1 for line in stream if line.strip()) != count:
            raise ValueError(f"Official evaluator returned a different number of rows than the {count} input images.")
    summary = subprocess.run([args.python, str(summary_script), str(output)], cwd=checkout, check=True, text=True, stdout=subprocess.PIPE).stdout
    output.with_suffix(".summary.txt").write_text(summary, encoding="utf-8")
    print(summary, end="")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for name, handler in (("generate", generate), ("evaluate", evaluate)):
        cmd = subcommands.add_parser(name)
        cmd.add_argument("--checkout", type=Path, default=DEFAULT_CHECKOUT)
        cmd.add_argument("--images", type=Path, required=True)
        cmd.add_argument("--samples-per-prompt", type=int, default=4)
        cmd.set_defaults(handler=handler)
    gen = subcommands.choices["generate"]
    gen.add_argument("--model", type=Path, required=True)
    gen.add_argument("--lora", type=Path)
    gen.add_argument("--device", default="cuda:0")
    gen.add_argument("--balanced", action="store_true", help="Place the Diffusers pipeline across visible GPUs")
    gen.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--start", type=int, default=0, help="Inclusive official prompt index")
    gen.add_argument("--stop", type=int, help="Exclusive official prompt index")
    gen.add_argument("--pipeline-kwargs", default="{}", help="JSON object passed to the Diffusers pipeline")
    ev = subcommands.choices["evaluate"]
    ev.add_argument("--python", default=sys.executable, help="Interpreter in the official GenEval environment")
    ev.add_argument("--detector", type=Path, required=True, help="Official Mask2Former weight directory")
    ev.add_argument("--model-config", type=Path, help="Optional path to the official Mask2Former MMDetection config")
    ev.add_argument("--clip-cache", type=Path, help="Optional OpenCLIP weight cache")
    ev.add_argument("--output", type=Path, required=True, help="Official per-image JSONL results")
    ev.add_argument("--allow-partial", action="store_true", help="Evaluate a subset for debugging")
    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except (OSError, ValueError, RuntimeError, ImportError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"GenEval failed: {exc}\n")


if __name__ == "__main__":
    main()
