"""Distribute H3 rewriting and Omni scoring by video across shared-storage nodes."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from heapq import merge
import hashlib
from itertools import chain, islice
import json
from pathlib import Path
import time

from . import pipeline
from .prompts import atomic_json, prepare_guides


def _node_dir(directory, rank):
    return directory / f"rank-{rank:04d}"


def _prepare(args, directory):
    rows, prepared = pipeline.load_rewrite_inputs(args, stream=True)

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
            family = row["family"]
            buckets[row["duration_bucket"]] += 1
            audio += int(row["has_audio"])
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
    if row_count:
        if args.prompt_mode == "local":
            from .local_rewriter import checkpoint_paths

            families = [family for family, nodes in counts.items() if sum(nodes)]
            checkpoint_paths(args.rewriter_model_dir or args.root / "models", families)
        elif args.prompt_mode == "api":
            prepare_guides(args.root / ".pipeline" / "h3_guides")


def _compute(args, node):
    errors = []
    rows = [row for _, row in pipeline.iter_jsonl(node / "input.jsonl")]
    print(f"Stage {args.stage}: node {args.node_rank} processing {len(rows)} local input rows", flush=True)
    result = pipeline.rewrite_batch(rows, args, errors)
    result.sort(key=lambda row: row["sample_id"])
    output_count = len(result)
    pipeline.write_records(node / "result.jsonl", result)
    pipeline.write_records(node / "errors.jsonl", errors)
    print(f"Stage {args.stage}: node {args.node_rank} wrote {output_count} task rows "
          f"with {len(errors)} errors. Waiting for global publication.", flush=True)


def _score_rank(row, num_nodes):
    # The same clip can have nonadjacent T2AV and I2AV rows.
    key = hashlib.blake2b(row["asset_id"].encode(), digest_size=8).digest()
    return int.from_bytes(key, "little") % num_nodes


def _manifest_version(root):
    canonical = root / "dataset.json"
    if canonical.is_file():
        paths = [canonical]
    else:
        paths = [root / f"{family}_dataset" / name for family in pipeline.FAMILY_TASKS
                 for name in pipeline.SPLIT_FILES.values()]
        paths = [path for path in paths if path.is_file()]
    version = []
    for path in paths:
        stat = path.stat()
        version.append([str(path.relative_to(root)), stat.st_size, stat.st_mtime_ns])
    return version


def _update_score_digest(digest, row):
    # Bind every outcome, including failed attempts, to its position within the rank.
    entry = json.dumps([row["sample_id"], row["quality"]], sort_keys=True, ensure_ascii=False)
    digest.update(entry.encode())
    digest.update(b"\n")


def _compute_score(args, node):
    from .omni_score import iter_scored_records

    node.mkdir(parents=True, exist_ok=True)
    version = _manifest_version(args.root)
    rows = (row for row in pipeline.iter_rewritten_records(args.root, keep_fingerprinted_scores=True)
            if _score_rank(row, args.num_nodes) == args.node_rank)
    print(f"Stage score: node {args.node_rank} streaming its clips from the published manifest", flush=True)
    digest = hashlib.sha256()
    count = 0
    with pipeline.ScoreErrors(node / "errors.jsonl") as errors:
        first = next(rows, None)
        if first is not None:
            for row in iter_scored_records(chain((first,), rows), args, errors):
                _update_score_digest(digest, row)
                count += 1
                if count % 5000 == 0:
                    print(f"Stage score: node {args.node_rank} checked {count} task rows "
                          f"(including cache hits), {errors.count} errors", flush=True)
    atomic_json(node / "scores.json", {"input": version, "rows": count, "digest": digest.hexdigest()})
    print(f"Stage score: node {args.node_rank} processed {count} task rows with {errors.count} errors. "
          "Waiting for global publication.", flush=True)


def _load_score(item):
    rank, row, failed = item
    if not failed:
        path = Path(row["prompt_path"]).with_name(f"score_{row['task']}.json")
        row["quality"] = pipeline.read_records(path)
    return rank, row


def _ordered_scores(args, nodes):
    version = _manifest_version(args.root)
    summaries = [pipeline.read_records(node / "scores.json") for node in nodes]
    if any(summary["input"] != version for summary in summaries):
        raise ValueError("Rewritten manifest changed during distributed scoring")
    digests = [hashlib.sha256() for _ in nodes]
    counts = [0] * len(nodes)
    # Errors are emitted in rank input order. A failed row may still have a score
    # file from an older rubric, so never read its sidecar for this publication.
    errors = [pipeline.iter_jsonl(node / "errors.jsonl") for node in nodes]
    head = [next(items, None) for items in errors]

    def work():
        for row in pipeline.iter_rewritten_records(args.root):
            rank = _score_rank(row, len(nodes))
            failed = head[rank] is not None and head[rank]["key"] == row["sample_id"]
            if failed:
                head[rank] = next(errors[rank], None)
            yield rank, row, failed

    items = work()
    with ThreadPoolExecutor(max_workers=16) as pool:
        while batch := list(islice(items, 128)):
            for rank, row in pool.map(_load_score, batch):
                _update_score_digest(digests[rank], row)
                counts[rank] += 1
                yield row
    # write_manifests only replaces published files after exhausting this generator.
    for rank, summary in enumerate(summaries):
        if (counts[rank] != summary["rows"] or digests[rank].hexdigest() != summary["digest"]
                or head[rank] is not None):
            raise ValueError(f"Scored row count, identity or quality differs from the run on node {rank}")
    if _manifest_version(args.root) != version:
        raise ValueError("Rewritten manifest changed during score publication")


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
    root = args.root
    summary_path = root / "report.json"
    if args.stage == "score":
        summary = pipeline.read_records(summary_path) if summary_path.is_file() else {}
        print(f"Stage score: publishing final manifests from {len(nodes)} nodes", flush=True)
        stats = pipeline.publish_scores(root, _ordered_scores(args, nodes), started)
        score_errors, total_errors = pipeline.publish_score_errors(root, [node / "errors.jsonl" for node in nodes])
        summary.update(manifest_records=stats["task_prompts"], scoring=stats, errors=total_errors)
        atomic_json(summary_path, summary)
        atomic_json(directory / "status.json", {"exit_code": int(bool(score_errors))})
        return

    errors = [e for node in nodes for e in pipeline.iter_jsonl(node / "errors.jsonl")]
    status = int(bool(errors))
    plan = pipeline.read_records(directory / "plan.json")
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
    summary["errors"] = len(errors)
    pipeline.write_records(root / "logs" / "errors.jsonl", errors)
    atomic_json(summary_path, summary)
    atomic_json(directory / "status.json", {"exit_code": status})


def distributed_tasks(args, sync):
    started = time.monotonic()
    directory = Path(sync.directory)
    node = _node_dir(directory, args.node_rank)
    if args.stage == "score":
        _compute_score(args, node)
    else:
        if args.node_rank == 0:
            _prepare(args, directory)
        sync.barrier("task_inputs")
        _compute(args, node)
    sync.barrier("task_results")
    if args.node_rank == 0:
        _publish(args, directory, started)
    sync.barrier("task_published")
    return pipeline.read_records(directory / "status.json")["exit_code"]
