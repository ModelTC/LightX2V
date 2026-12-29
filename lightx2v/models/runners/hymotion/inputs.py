"""Parse the original user TXT/JSON motion-job formats."""

import json
import os
import random
import re
from collections import Counter
from pathlib import Path

from lightx2v.models.runners.request_args import create_request_model

from .request_spec import SPECS

OutputOptions = create_request_model("HYMotionOutputOptions", {key: SPECS["hymotion"].tasks["t2m"][key] for key in ("seeds", "num_seeds", "output_format")})


def validate_inputs(info):
    OutputOptions.model_validate(info, from_attributes=True, strict=True)
    if info.seeds == []:
        raise ValueError("seeds must not be empty")
    batch = info.input_text_dir is not None
    if batch and (info.prompt or info.duration is not None or info.output_filename is not None):
        raise ValueError("Batch prompts, durations and output basenames come from the TXT/JSON entries")
    if not batch and not isinstance(info.prompt, str) and not (info.disable_rewrite and info.disable_duration_est):
        raise ValueError("Use TXT/JSON input files to rewrite and estimate each prompt separately")
    if info.save_result_path and info.output_dir is not None:
        raise ValueError("Choose output_dir/output_filename or save_result_path")


def input_files(path):
    path = Path(path)
    if path.is_file():
        if path.suffix.lower() not in (".txt", ".json"):
            raise ValueError("HY-Motion input files must be TXT or JSON")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(path)

    files = []
    for folder, _, names in os.walk(path, followlinks=True):
        for name in names:
            entry = Path(folder) / name
            if not name.startswith(".") and entry.suffix.lower() in (".txt", ".json") and entry.is_file():
                files.append(entry)
    return files


def random_seeds(count):
    return [random.randint(0, 999) for _ in range(count)]


def read_tasks(path, output_dir, num_seeds, seeds=None):
    output_dir = Path(output_dir)
    is_txt = path.suffix.lower() == ".txt"
    content = path.read_text(encoding="utf-8")
    groups = {"": content.splitlines()} if is_txt else json.loads(content)
    tasks = []
    for group, lines in groups.items():
        if "_chn" in group or "GENERATE_PROMPT_FORMAT" in group:
            continue
        folder = output_dir / group
        if not folder.resolve().is_relative_to(output_dir.resolve()):
            raise ValueError("Input groups must stay inside output_dir")
        for index, line in enumerate(lines):
            line = line.strip()
            if is_txt and not line:
                continue
            parts = line.split("#")
            prompt = parts[0].strip()
            frames = int(parts[1]) if len(parts) > 1 else 100
            identifier = parts[2] if len(parts) > 2 else str(index)
            identifier = int(re.sub(r"\s+", "", identifier.replace(".", "_").replace("/", "__")))
            tasks.append(dict(prompt=prompt, duration=frames / 30.0, seeds=list(seeds) if seeds is not None else random_seeds(num_seeds), output_dir=folder, output_filename=f"{identifier:08d}"))
    return tasks


def read_batch(input_path, output_dir, count, seeds):
    batch = [(path, read_tasks(path, output_dir, count, seeds)) for path in sorted(input_files(input_path))]
    prefixes = Counter(task["output_dir"].resolve() / task["output_filename"] for _, tasks in batch for task in tasks)
    for file_index, (path, tasks) in enumerate(batch):
        seen = set()
        for task in tasks:
            prefix = task["output_dir"].resolve() / task["output_filename"]
            if prefix in seen:
                raise ValueError(f"Duplicate motion ID in {path}: {prefix.name}")
            seen.add(prefix)
            if prefixes[prefix] > 1:
                task["output_filename"] += f"_file{file_index:03d}"
    return batch


def save_batch_results(results, output_dir):
    from lightx2v.models.networks.hymotion.export.motion import motion_timestamp

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = motion_timestamp()[:-3]
    details = output_dir / f"batch_results_{timestamp}.json"
    details.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    total = sum(row["total"] for row in results)
    success = sum(row["success"] for row in results)
    failed = sum(row["failed"] for row in results)
    lines = [
        f"Batch processing summary - {timestamp}",
        "=" * 50,
        f"Number of processed files: {len(results)}",
        f"Total number of texts: {total}",
        f"Number of successful tasks: {success}",
        f"Number of failed tasks: {failed}",
        f"Success rate: {success / total * 100 if total else 0:.1f}%",
        "",
    ]
    for row in results:
        lines.extend((f"File: {row['basename']}", f"  Total: {row['total']}, Success: {row['success']}, Failed: {row['failed']}", f"  Number of saved files: {len(row['saved_files'])}", ""))
    summary = output_dir / f"batch_summary_{timestamp}.txt"
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(details), str(summary)
