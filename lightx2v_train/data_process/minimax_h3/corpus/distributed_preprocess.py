"""Prepare disjoint source videos, then distribute every window for captioning."""

from contextlib import ExitStack
from heapq import merge
from itertools import chain, islice
import json
from operator import itemgetter

from .omni_caption import caption_samples
from .pipeline import iter_jsonl, publish_captions, publish_media, read_records, run_media, write_records
from .prompts import atomic_json


def source_shard(path, rank, world):
    if path.suffix == ".json":
        return read_records(path)[rank::world]
    with path.open(encoding="utf-8") as handle:
        rows = (line for line in handle if line.strip())
        return [json.loads(line) for line in islice(rows, rank, None, world)]


def ordered_rows(nodes, relative_path):
    return merge(*(iter_jsonl(node / relative_path) for node in nodes), key=itemgetter("key"))


def joined_rows(nodes, relative_path):
    return chain.from_iterable(iter_jsonl(node / relative_path) for node in nodes)


def distribute_rows(samples, writers):
    for index, sample in enumerate(samples):
        writers[index % len(writers)].write(json.dumps(sample, ensure_ascii=False) + "\n")
        yield sample


def distribute_captions(root, nodes):
    with ExitStack() as stack:
        writers = [stack.enter_context((node / "caption_inputs.jsonl").open("w", encoding="utf-8")) for node in nodes]
        samples = distribute_rows(ordered_rows(nodes, ".pipeline/prepared.jsonl"), writers)
        publish_media(root, samples, joined_rows(nodes, "logs/media_errors.jsonl"),
                      joined_rows(nodes, "logs/media_skipped.jsonl"))


def distributed_preprocess(args, sync):
    """All participating nodes must share the source, output and rendezvous directories."""
    workspace = sync.directory
    nodes = [workspace / f"rank-{i:04d}" for i in range(args.num_nodes)]
    node = nodes[args.node_rank]
    sources = source_shard(args.local_manifest or args.root / "raw" / "sources.jsonl", args.node_rank, args.num_nodes)
    samples, media_errors, skipped = run_media(sources, args, result_root=node)
    prepared_count = len(samples)
    media_error_count = len(media_errors)
    del samples, sources, media_errors, skipped
    sync.barrier("media-ready")

    if args.node_rank == 0:
        distribute_captions(args.root, nodes)
    sync.barrier("caption-inputs-ready")

    errors = []
    windows = read_records(node / "caption_inputs.jsonl")
    print(f"Stage 2: node {args.node_rank} captioning {len(windows)} windows", flush=True)
    captioned = caption_samples(windows, args, errors)
    write_records(node / "captioned.jsonl", captioned)
    write_records(node / "caption_errors.jsonl", errors)
    atomic_json(node / "result.json", {"prepared": prepared_count, "captioned": len(captioned),
                                       "errors": media_error_count + len(errors)})
    del windows, captioned
    sync.barrier("captions-ready")

    if args.node_rank == 0:
        counts = [read_records(path / "result.json") for path in nodes]
        total = sum(r["prepared"] for r in counts)
        publish_captions(args.root, ordered_rows(nodes, "captioned.jsonl"), total,
                         sum(r["captioned"] for r in counts), joined_rows(nodes, "caption_errors.jsonl"))
        atomic_json(workspace / "result.json", {"errors": sum(r["errors"] for r in counts)})
    sync.barrier("preprocess-published")
    return int(bool(read_records(workspace / "result.json")["errors"]))
