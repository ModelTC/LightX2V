"""Distribute H3 rewriting and Omni scoring by video across shared-storage nodes."""

from collections import Counter
from contextlib import ExitStack
from heapq import merge
from itertools import zip_longest
import json
from pathlib import Path
import time

from . import pipeline
from .prompts import atomic_json, prepare_guides


def _node_dir(directory, rank):
    return directory / f"rank-{rank:04d}"


def _prepare(args, directory):
    if args.stage == "rewrite":
        rows, prepared = pipeline.load_rewrite_inputs(args, stream=True)
    else:
        rows = pipeline.iter_rewritten_records(args.root)
        prepared = None

    counts = {family: [0] * args.num_nodes for family in pipeline.FAMILY_TASKS}
    load = [0] * args.num_nodes
    owner = {}
    buckets = Counter()
    audio = 0
    row_count = 0
    with ExitStack() as stack:
        shards = []
        for rank in range(args.num_nodes):
            node = _node_dir(directory, rank)
            node.mkdir(parents=True, exist_ok=True)
            shards.append(stack.enter_context((node / "input.jsonl").open("w", encoding="utf-8")))
        for index, row in enumerate(rows):
            row_count += 1
            asset = row["asset_id"]
            if args.stage == "rewrite":
                family = row["family"]
                buckets[row["duration_bucket"]] += 1
                audio += int(row["has_audio"])
            else:
                family = "ref2av" if row["task"] == "ref2av" else "fl2av"
            if asset not in owner:
                rank = min(range(args.num_nodes), key=lambda r: (counts[family][r], load[r], r))
                owner[asset] = rank
                counts[family][rank] += 1
                load[rank] += 1
            rank = owner[asset]
            shards[rank].write(json.dumps([index, row], ensure_ascii=False) + "\n")
    atomic_json(directory / "plan.json", {
        "prepared": prepared, "input_rows": row_count, "assets_per_node": load,
        "duration_buckets": {str(b): buckets[b] for b in (4, 6, 8, 10, 12, 15)}, "has_audio_assets": audio,
    })

    # The local H3 loader writes a revision stamp; the API client creates a guide
    # snapshot. Finish these writes once before workers open either shared cache.
    print(f"Stage {args.stage}: assigned {row_count} rows, {len(owner)} assets across nodes {load}", flush=True)
    if args.stage == "rewrite" and row_count:
        if args.prompt_mode == "local":
            from .local_rewriter import checkpoint_paths

            families = [family for family, nodes in counts.items() if sum(nodes)]
            checkpoint_paths(args.rewriter_model_dir or args.root / "models", families)
        elif args.prompt_mode == "api":
            prepare_guides(args.root / ".pipeline" / "h3_guides")


def _compute(args, node):
    errors = []
    indices, rows = [], []
    for index, row in pipeline.iter_jsonl(node / "input.jsonl"):
        indices.append(index)
        rows.append(row)
    print(f"Stage {args.stage}: node {args.node_rank} processing {len(rows)} local input rows", flush=True)
    if args.stage == "rewrite":
        result = pipeline.rewrite_batch(rows, args, errors)
        result.sort(key=lambda row: row["sample_id"])
        output_count = len(result)
    else:
        from .omni_score import score_records

        # Only project quality back into the frozen inputs. Workers cannot reorder
        # or modify either conditioning, timestamps, or final prompt during publication.
        graded = score_records(rows, args, errors) if rows else []
        if len(graded) != len(indices):
            raise ValueError(f"Scoring changed the number of rows in {node}")
        output_count = len(graded)
        result = ([index, record["sample_id"], record["quality"]] for index, record in zip(indices, graded))
    pipeline.write_records(node / "result.jsonl", result)
    pipeline.write_records(node / "errors.jsonl", errors)
    print(f"Stage {args.stage}: node {args.node_rank} wrote {output_count} task rows "
          f"with {len(errors)} errors. Waiting for global publication.", flush=True)


def _score_rows(node):
    inputs = pipeline.iter_jsonl(node / "input.jsonl")
    results = pipeline.iter_jsonl(node / "result.jsonl")
    for original, scored in zip_longest(inputs, results):
        if original is None or scored is None:
            raise ValueError(f"Scored row count differs from the input in {node}")
        index, row = original
        position, sample_id, quality = scored
        if position != index or sample_id != row["sample_id"]:
            raise ValueError(f"Scored row differs from its input at {node}, index {index}")
        row["quality"] = quality
        yield index, row


def _ordered_scores(nodes, expected_count, stats):
    rows = merge(*(_score_rows(node) for node in nodes), key=lambda entry: entry[0])
    for expected, (index, row) in enumerate(rows):
        if index != expected:
            raise ValueError(f"Incomplete or duplicated score output at index {expected}")
        stats["task_prompts"] += 1
        if row["quality"] is not None:
            stats["scored"] += 1
            stats["total_score"] += row["quality"]["score"]
        yield row
    if stats["task_prompts"] != expected_count:
        raise ValueError("Incomplete distributed score output")


def _ordered_rewrites(nodes, splits, tasks, assets):
    prior = None
    shards = (pipeline.iter_jsonl(node / "result.jsonl") for node in nodes)
    for row in merge(*shards, key=lambda r: r["sample_id"]):
        if row["sample_id"] == prior:
            raise ValueError(f"Duplicate rewritten sample: {prior}")
        prior = row["sample_id"]
        assets.add(row["asset_id"])
        splits[row["split"]] += 1
        tasks[row["task"]] += 1
        yield row


def _previous_errors(root, *names):
    return [err for name in names if (path := root / "logs" / name).is_file() for err in pipeline.iter_jsonl(path)]


def _publish(args, directory, started):
    nodes = [_node_dir(directory, rank) for rank in range(args.num_nodes)]
    errors = [e for node in nodes for e in pipeline.iter_jsonl(node / "errors.jsonl")]
    plan = pipeline.read_records(directory / "plan.json")
    root = args.root
    summary_path = root / "report.json"
    if args.stage == "score":
        previous = [e for e in _previous_errors(root, "errors.jsonl") if e["stage"] != "score"]
        summary = pipeline.read_records(summary_path) if summary_path.exists() else {}
        stats = {"task_prompts": 0, "scored": 0, "unscored": 0, "mean_score": None}
        stats["total_score"] = 0.0
        pipeline.write_manifests(root, _ordered_scores(nodes, plan["input_rows"], stats))
        total_score = stats.pop("total_score")
        stats["unscored"] = stats["task_prompts"] - stats["scored"]
        if stats["scored"]:
            stats["mean_score"] = round(total_score / stats["scored"], 3)
        stats["elapsed_seconds"] = round(time.monotonic() - started, 2)
        summary.update(manifest_records=stats["task_prompts"], scoring=stats)
        pipeline.write_records(root / "logs" / "score_errors.jsonl", errors)
        print(f"Stage 4: {stats['scored']}/{stats['task_prompts']} prompts scored in {root / 'dataset.json'}", flush=True)
        status = int(bool(errors))
        errors = previous + errors
    else:
        splits, tasks = Counter(), Counter()
        assets = set()

        pipeline.write_manifests(root, _ordered_rewrites(nodes, splits, tasks, assets))
        summary = {
            "prepared_video_assets": plan["prepared"], "selected_video_assets": plan["input_rows"],
            "rewritten_video_assets": len(assets), "manifest_records": sum(tasks.values()),
            "split_records": {split: splits[split] for split in pipeline.SPLIT_FILES},
            "task_counts": {task: tasks[task] for task in ("t2av", "i2av", "ref2av")},
            "duration_buckets": plan["duration_buckets"], "has_audio_assets": plan["has_audio_assets"],
            "skipped_sources": len(_previous_errors(root, "media_skipped.jsonl")),
            "elapsed_seconds": round(time.monotonic() - started, 2), "latent_caches_created": False,
        }
        errors = _previous_errors(root, "media_errors.jsonl", "caption_errors.jsonl") + errors
        print(f"Stage 3: {summary['manifest_records']} rewritten task prompts in {root / 'dataset.json'}", flush=True)
        status = int(bool(errors))
    summary["errors"] = len(errors)
    pipeline.write_records(root / "logs" / "errors.jsonl", errors)
    atomic_json(summary_path, summary)
    atomic_json(directory / "status.json", {"exit_code": status})


def distributed_tasks(args, sync):
    started = time.monotonic()
    directory = Path(sync.directory)
    if args.node_rank == 0:
        _prepare(args, directory)
    sync.barrier("task_inputs")
    _compute(args, _node_dir(directory, args.node_rank))
    sync.barrier("task_results")
    if args.node_rank == 0:
        _publish(args, directory, started)
    sync.barrier("task_published")
    return pipeline.read_records(directory / "status.json")["exit_code"]
