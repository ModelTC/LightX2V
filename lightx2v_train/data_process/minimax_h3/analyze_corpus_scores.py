"""Summarize the published stage-4 manifest and optionally export a filtered split."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from functools import lru_cache
import json
import math
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from corpus.pipeline import FAMILY_TASKS, SPLIT_FILES, iter_manifest
from corpus.prompts import atomic_json


DIMENSIONS = ("visual", "temporal", "audio", "conditioning")
TASKS = sorted(set.union(*FAMILY_TASKS.values()))


def scale_value(value):
    return type(value) in (int, float) and 0 <= value <= 10


def threshold(text):
    value = float(text)
    if not scale_value(value):
        raise argparse.ArgumentTypeError("expected a number from 0 to 10")
    return value


def summarize(counts):
    n = sum(counts.values())
    percentiles = {}
    cumulative = 0
    for value, count in sorted(counts.items()):
        cumulative += count
        for p in (10, 25, 50, 75, 90):
            if cumulative >= math.ceil(n * p / 100):
                percentiles.setdefault(f"p{p}", value)
    return {
        "n": n, "mean": round(sum(v * c for v, c in counts.items()) / n, 4) if n else None,
        **percentiles, "counts": dict(sorted(counts.items())),
    }


@contextmanager
def selected_manifest(path):
    if path is None:
        yield None
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write("[")
            yield handle
            handle.write("\n]\n")
            handle.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def rows_with_cached_scores(rows, counts, evaluators, expected_evaluator=None):
    from corpus import omni_score

    # Adjacent T2AV and I2AV rows usually refer to the same immutable video.
    video_digest = lru_cache(maxsize=64)(omni_score.file_digest)
    for row in rows:
        if row.get("quality") is not None:
            yield row
            continue
        path = Path(row["prompt_path"]).with_name(f"score_{row['task']}.json")
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            counts["missing"] += 1
        except (ValueError, UnicodeError):
            counts["malformed"] += 1
        else:
            try:
                model = saved["evaluator"]
                if not isinstance(model, str) or not model or not scale_value(saved["score"]):
                    raise ValueError("invalid score or evaluator")
                if saved["rubric_version"] != omni_score.RUBRIC_VERSION or (expected_evaluator and model != expected_evaluator):
                    counts["model_or_rubric_mismatch"] += 1
                elif saved["fingerprint"] != omni_score.fingerprint(row, model, video_digest(row["teacher_video"])):
                    counts["stale"] += 1
                else:
                    names = ["visual", "temporal", "audio"]
                    if row["task"] != "t2av":
                        names.append("conditioning")
                    dims = omni_score.checked_dimensions(saved["dimensions"], names)
                    if saved["score"] != omni_score.quality(dims, model, saved["fingerprint"])["score"]:
                        raise ValueError("inconsistent weighted score")
                    row["quality"] = saved
                    counts["verified"] += 1
                    evaluators[model] += 1
            except FileNotFoundError:
                counts["missing_media"] += 1
            except (ValueError, KeyError, TypeError):
                counts["malformed"] += 1
        yield row


def analyze(args):
    metrics = {key: Counter() for key in ("score", *DIMENSIONS)}
    totals = Counter()
    grouped = defaultdict(Counter)
    missing = Counter()
    cutoffs = Counter()
    asset_ids, selected_assets = set(), set()
    eligible = selected = rows = 0
    minima = {name: getattr(args, "min_" + name) for name in DIMENSIONS
              if getattr(args, "min_" + name) is not None}
    records = iter_manifest(args.root / "dataset.json")
    cache, evaluators = Counter(), Counter()
    if args.from_cache:
        records = rows_with_cached_scores(records, cache, evaluators, args.evaluator)
    with selected_manifest(args.output) as handle:
        for rows, row in enumerate(records, start=1):
            if rows % (5000 if args.from_cache else 50000) == 0:
                detail = f", {cache['verified']:,} verified sidecars" if args.from_cache else ""
                print(f"Read {rows:,} task rows{detail}", file=sys.stderr, flush=True)
            task = row["task"]
            asset_ids.add(row["asset_id"])
            keys = [(name, row[name]) for name in ("task", "dataset", "split")]
            totals.update(keys)
            quality = row.get("quality")
            if quality is None:
                missing["unscored"] += 1
                continue
            if not isinstance(quality, dict) or not scale_value(quality.get("score")):
                missing["invalid_total"] += 1
                continue
            score = quality["score"]
            metrics["score"][score] += 1
            for key in keys:
                grouped[key][score] += 1
            dimensions = quality.get("dimensions")
            values = {}
            for name in DIMENSIONS:
                if name == "conditioning" and task == "t2av":
                    continue
                entry = dimensions.get(name) if isinstance(dimensions, dict) else None
                if isinstance(entry, dict) and scale_value(entry.get("score")):
                    values[name] = entry["score"]
                    metrics[name][values[name]] += 1
            if row["split"] != args.split or task not in args.tasks:
                continue
            eligible += 1
            if any(values.get(name, -1) < limit for name, limit in minima.items()
                   if name != "conditioning" or task != "t2av"):
                continue
            cutoffs[score] += 1
            if score >= args.min_score:
                if handle is not None:
                    handle.write((",\n" if selected else "\n") + json.dumps(row, ensure_ascii=False))
                selected += 1
                selected_assets.add(row["asset_id"])
        if handle is not None and not metrics["score"]:
            raise ValueError(f"No valid scores to export. Sidecar checks: {dict(cache)}")

    groups = {name: {} for name in ("task", "dataset", "split")}
    for (name, value), total in sorted(totals.items()):
        groups[name][value] = {"rows": total, **summarize(grouped[name, value])}
    return {
        "rows": rows, "assets": len(asset_ids), "unscored": missing["unscored"],
        "invalid_total": missing["invalid_total"],
        "verified_sidecars": dict(cache) if args.from_cache else None,
        "sidecar_evaluators": dict(evaluators),
        "scores": {key: summarize(counts) for key, counts in metrics.items()}, "groups": groups,
        "selection": {
            "split": args.split, "tasks": args.tasks, "minimum": {"score": args.min_score, **minima},
            "eligible_scored_rows": eligible, "kept_rows": selected, "kept_assets": len(selected_assets),
            "kept_by_total_cutoff": {str(x): sum(n for v, n in cutoffs.items() if v >= x) for x in (6, 7, 8, 9)},
        },
    }


def print_report(report):
    scores = report["scores"]
    total = scores["score"]
    print(f"Task rows {report['rows']:,} | unique clips {report['assets']:,} | scored {total['n']:,} | "
          f"unscored {report['unscored']:,} | invalid total {report['invalid_total']:,}")
    if report["verified_sidecars"] is not None:
        print("Sidecar checks:", report["verified_sidecars"], "| evaluators:", report["sidecar_evaluators"])
    print("\nTotal score distribution (scored rows)")
    bins = Counter()
    for value, count in total["counts"].items():
        bins[int(value)] += count
    for i in range(11):
        label = f"[{i},{i + 1})" if i < 10 else "10"
        print(f"  {label:>7}  {bins[i]:>9,}  {bins[i] / max(1, total['n']):>7.1%}")
    print("\nMetric               n      mean    P10    P25    P50    P75    P90")
    for name, stats in scores.items():
        columns = " ".join(f"{stats[k]:>6.2f}" if stats.get(k) is not None else "     -" for k in
                           ("mean", "p10", "p25", "p50", "p75", "p90"))
        print(f"  {name:<13} {stats['n']:>8,}    {columns}")
    for name, groups in report["groups"].items():
        print(f"\nBy {name:<10}     scored / rows        mean    P50")
        for value, stats in groups.items():
            print(f"  {value:<14} {stats['n']:>8,} / {stats['rows']:<8,}  "
                  f"{stats.get('mean') if stats['n'] else '-':>6}  {stats.get('p50', '-'):>5}")
    s = report["selection"]
    print(f"\nCutoffs for {s['split']} ({', '.join(s['tasks'])}), after dimension thresholds")
    for cutoff, count in s["kept_by_total_cutoff"].items():
        print(f"  >= {cutoff}: {count:>8,}  ({count / max(1, s['eligible_scored_rows']):.1%} of scored rows in scope)")
    print(f"Selected {s['kept_rows']:,} task rows / {s['kept_assets']:,} unique clips at {s['minimum']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="CORPUS_ROOT containing the merged dataset.json")
    parser.add_argument("--from-cache", action="store_true",
                        help="fill missing scores from verified per-task sidecars for this analysis")
    parser.add_argument("--evaluator", help="only accept sidecars from this exact stage-4 model identifier")
    parser.add_argument("--report", type=Path, help="write exact score counts and summaries to a new JSON file")
    parser.add_argument("--output", type=Path, help="write selected original rows to a new JSON training manifest")
    parser.add_argument("--split", choices=SPLIT_FILES, default="train", help="split to select (default: train)")
    parser.add_argument("--tasks", choices=TASKS, nargs="+", default=TASKS, help="tasks to select (default: all)")
    parser.add_argument("--min-score", type=threshold, default=0, help="inclusive minimum published total score")
    for name in DIMENSIONS:
        parser.add_argument("--min-" + name, type=threshold,
                            help="inclusive minimum; conditioning applies only to image-conditioned tasks")
    args = parser.parse_args()
    if args.evaluator and not args.from_cache:
        parser.error("--evaluator applies to --from-cache")
    paths = [p.resolve() for p in (args.output, args.report) if p is not None]
    reserved = {(args.root / name).resolve() for name in ("dataset.json", "report.json")}
    if len(set(paths)) != len(paths) or any(p.exists() or p in reserved for p in paths):
        parser.error("--output and --report must be distinct new files (existing files are preserved)")
    official = args.root / "report.json"
    scoring = None
    if official.is_file():
        with official.open(encoding="utf-8") as handle:
            scoring = json.load(handle).get("scoring")
    if scoring:
        print(f"Stage 04 report: {scoring['scored']:,} / {scoring['task_prompts']:,} scored, "
              f"{scoring['unscored']:,} unscored", flush=True)
    else:
        print("Stage 04 has no published scoring summary in report.json.", file=sys.stderr)
    report = analyze(args)
    report["published_scoring"] = scoring
    published_count = report["scores"]["score"]["n"] - (report["verified_sidecars"] or {}).get("verified", 0)
    if scoring and (report["rows"], published_count) != (scoring["task_prompts"], scoring["scored"]):
        print("The manifest counts differ from report.json. Check the latest 04_score log.", file=sys.stderr)
    print_report(report)
    if not report["scores"]["score"]["n"]:
        print("No valid scores in this scan. Check stage 04 and the per-task score files.", file=sys.stderr)
    if args.report:
        atomic_json(args.report, report)


if __name__ == "__main__":
    main()
