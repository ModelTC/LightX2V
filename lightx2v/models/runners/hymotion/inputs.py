"""Parse the original user TXT/JSON motion-job formats."""

import json
import random
import re
from collections import Counter
from pathlib import Path


def input_files(path):
    path = Path(path)
    if path.is_file():
        if path.suffix.lower() not in (".txt", ".json"):
            raise ValueError("HY-Motion input files must be TXT or JSON")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(path)

    def scan(folder, suffix):
        for entry in folder.iterdir():
            if entry.is_file() and not entry.name.startswith(".") and entry.suffix.lower() == suffix:
                yield entry
            elif entry.is_dir():
                yield from scan(entry, suffix)

    return [file for suffix in (".json", ".txt") for file in scan(path, suffix)]


def random_seeds(count):
    return [random.randint(0, 999) for _ in range(count)]


def read_tasks(path, output_dir, num_seeds, seeds=None):
    output_dir = Path(output_dir)
    if path.suffix.lower() == ".txt":
        groups = {"": path.read_text(encoding="utf-8").splitlines()}
    else:
        groups = json.loads(path.read_text(encoding="utf-8"))
    tasks = []
    for group, lines in groups.items():
        if "_chn" in group or "GENERATE_PROMPT_FORMAT" in group:
            continue
        folder = output_dir / group
        if not folder.resolve().is_relative_to(output_dir.resolve()):
            raise ValueError("Input groups must stay inside output_dir")
        for index, line in enumerate(lines):
            if path.suffix.lower() == ".txt" and not line.strip():
                continue
            parts = line.strip().split("#")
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
