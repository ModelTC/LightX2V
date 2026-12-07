"""Prepare audiovisual clips, rewrite task prompts and score the final pairs."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack, contextmanager
import hashlib
from itertools import islice
import json
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import time

from .media import CLIP_DURATION, CLIP_FRAMES, FPS, MAX_PIXELS, IncompleteClipError, choose_geometry, extract_first_frame, probe_video, transcode_segment
from .prompts import PROMPT_SCHEMA_VERSION, TokenHubRewriter, atomic_json, finalize_rewrite, prepare_guides, render_cinedance_excerpt, render_prompt, validate_rewrite
from .segments import audit_annotated_cuts, duration_bucket, parse_shot_prompt, plan_clip_windows, slice_annotations
from .sources import DEFAULT_DOWNLOAD_WORKERS


PIPELINE_VERSION = 7
DEVICE = "cpu"
FAMILY_TASKS = {"fl2av": {"t2av", "i2av"}, "ref2av": {"ref2av"}}
SPLIT_FILES = {"train": "dataset.json", "validation": "validation.json", "review": "review.json"}
ANNOTATION_FIELDS = ("shots", "transcript", "transcripts", "characters", "scenes", "speakers", "audio", "audio_segments", "cropped_segments")


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def iter_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def read_records(path):
    if Path(path).suffix == ".json":
        with Path(path).open(encoding="utf-8") as handle:
            return json.load(handle)
    return list(iter_jsonl(path))


def iter_manifest(path, chunk_size=1 << 20):
    """Read an array one object at a time, including externally pretty-printed manifests."""
    decoder = json.JSONDecoder()
    with Path(path).open(encoding="utf-8") as handle:
        buffer, index = "", 0

        def peek():
            nonlocal buffer, index
            while True:
                index = json.decoder.WHITESPACE.match(buffer, index).end()
                if index < len(buffer):
                    return buffer[index]
                buffer, index = handle.read(chunk_size), 0
                if not buffer:
                    return ""

        if peek() != "[":
            raise ValueError(f"Expected a JSON array in {path}")
        index += 1
        if peek() != "]":
            while True:
                if peek() != "{":
                    raise ValueError(f"Expected a record in {path}")
                while True:
                    try:
                        record, index = decoder.raw_decode(buffer, index)
                        break
                    except json.JSONDecodeError:
                        additional = handle.read(chunk_size)
                        if not additional:
                            raise
                        buffer, index = buffer[index:] + additional, 0
                yield record
                separator = peek()
                if separator == "]":
                    break
                if separator != ",":
                    raise ValueError(f"Expected a JSON record separator in {path}")
                index += 1
        index += 1
        if peek():
            raise ValueError(f"Unexpected content after the JSON array in {path}")


@contextmanager
def atomic_text_output(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            yield handle
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def write_records(path, records):
    with atomic_text_output(path) as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def download_sources(args):
    from .sources import _preparation_lock, prepare_sources

    root = args.root / "raw"
    if args.local_manifest:
        with _preparation_lock(root):
            sources = read_records(args.local_manifest)
            marker = root / "sources.complete.json"
            marker.unlink(missing_ok=True)
            write_records(root / "sources.jsonl", sources)
            atomic_json(marker, {"local_manifest": str(args.local_manifest.resolve())})
    else:
        sources = prepare_sources(args.sources.split(","), root, parse_parts(args.cinedance_parts),
                                  args.max_records_per_source, keep_archives=not args.delete_extracted_archives,
                                  miradata_limit=args.miradata_limit, download_workers=args.download_workers)
    print(f"Stage 1: {len(sources)} source records in {root / 'sources.jsonl'}", flush=True)
    return sources


def initialize_worker(devices, next_worker):
    global DEVICE
    with next_worker.get_lock():
        DEVICE = devices[next_worker.value % len(devices)]
        next_worker.value += 1
    if DEVICE.startswith("cuda"):
        import torch
        torch.set_num_threads(1)
        torch.cuda.set_device(DEVICE)


def media_inputs(sample):
    return [sample["video"], *sample["reference_images"], sample["first_frame"], sample["source_image"],
            *(frame["path"] for frame in sample["caption_frames"])]


def annotation_gaps(shots, duration):
    gaps = []
    cursor = 0.0
    for shot in sorted(shots, key=lambda item: item["start"]):
        if shot["start"] > cursor + 1e-6:
            gaps.append({"start": cursor, "end": shot["start"]})
        cursor = max(cursor, shot["end"])
    if duration > cursor + 1e-6:
        gaps.append({"start": cursor, "end": round(duration, 9)})
    return gaps


def prepare_record(source, root, max_pixels):
    root = Path(root)
    video = Path(source["video"]).resolve()
    source = dict(source)
    source["video"] = str(video)
    input_paths = [video, *map(Path, source.get("reference_images", []))]
    if source.get("first_image"):
        input_paths.append(Path(source["first_image"]))
    stats = [path.stat() for path in input_paths]
    fingerprint = digest({"version": PIPELINE_VERSION, "source": source,
                          "inputs": [(s.st_size, s.st_mtime_ns) for s in stats],
                          "max_pixels": max_pixels})
    cache = root / ".pipeline" / "media" / f"{fingerprint}.json"
    if cache.is_file():
        samples = json.loads(cache.read_text())
        if all(Path(path).is_file() for sample in samples for path in media_inputs(sample) if path):
            return samples, None if samples else "no_complete_av_clips"
    metadata = probe_video(video)
    duration = metadata["video_start_time"] + metadata["video_duration"]
    dataset = source["dataset"]
    if not metadata["has_audio"]:
        return [], "missing_audio_stream"
    start = max(0.0, metadata["audio_start_time"], metadata["video_start_time"])
    end = min(duration, metadata["audio_start_time"] + metadata["audio_duration"])
    if end - start + 1e-6 < CLIP_DURATION:
        return [], "no_complete_av_clips"
    if dataset == "cinedance" and not source.get("shots"):
        parsed = parse_shot_prompt(source.get("original_prompt", ""))
        source["shots"] = parsed["shots"]
        source["characters"] = source.get("characters") or parsed["characters"]
    if dataset == "cinedance" and not source["shots"]:
        return [], "missing_shot_annotations"
    from .shot_detection import detect_video_shots
    detected = detect_video_shots(str(video), duration, DEVICE)
    audit = None
    if dataset != "cinedance":
        source["shots"] = detected
        source["shot_timing_origin"] = "transnetv2"
    else:
        source["shot_timing_origin"] = "source_annotation"
        audit = audit_annotated_cuts(source["shots"], detected)
    family = "ref2av" if source.get("task") == "ref2av" or source.get("reference_images") else "fl2av"
    if family == "ref2av" and not source.get("reference_images"):
        raise ValueError("Ref2AV source has no reference images")
    segments = plan_clip_windows(end - start, source["shots"], fps=FPS, num_frames=CLIP_FRAMES,
                                 start_time=start, anchor_shots=dataset == "cinedance",
                                 transcript=source.get("transcript"))
    width, height = choose_geometry(metadata["width"], metadata["height"], max_pixels)
    dataset_slug = re.sub(r"[^A-Za-z0-9_-]", "_", dataset)
    prepared = []
    for index, segment in enumerate(segments):
        asset_id = "h3_" + digest([fingerprint, index, segment["start"], segment["end"]])[:24]
        frames = CLIP_FRAMES
        bucket = duration_bucket(frames / FPS)
        directory = root / f"{family}_dataset" / "data" / f"le_{bucket}s" / dataset_slug / asset_id
        directory.mkdir(parents=True, exist_ok=True)
        output = directory / "video.mp4"
        try:
            measured = transcode_segment(video, output, start=segment["start"], end=segment["end"],
                                         width=width, height=height, num_frames=frames, device=DEVICE, encoder="cpu",
                                         source_metadata=metadata)
        except IncompleteClipError:
            continue
        if dataset == "miradata":
            from .miradata import MIN_AUDIO_PEAK, audio_peak
            if audio_peak(output) <= MIN_AUDIO_PEAK:
                continue
        annotations = slice_annotations(source, segment)
        shots = annotations["shots"]
        timing_origin = source["shot_timing_origin"]
        if not shots:
            if dataset == "cinedance":
                continue
            raise ValueError(f"No detected shot overlaps {asset_id} at {segment}")
        references = []
        for ref_index, reference in enumerate(source.get("reference_images", []), 1):
            reference = Path(reference)
            copied = directory / f"reference_{ref_index:02d}{reference.suffix.lower()}"
            shutil.copy2(reference, copied)
            references.append(str(copied))
        first_frame = extract_first_frame(output, directory / "first_frame.png") if family == "fl2av" else None
        source_image = None
        if source.get("first_image"):
            original = Path(source["first_image"])
            copied = directory / ("source_image" + original.suffix.lower())
            shutil.copy2(original, copied)
            source_image = str(copied)
        sample = {
            "key": f"{dataset}/{source['source_id']}/{index:03d}",
            "asset_id": asset_id, "source_id": source["source_id"], "dataset": dataset,
            "family": family, "directory": str(directory), "video": str(output),
            "first_frame": first_frame, "reference_images": references,
            "source_image": source_image,
            "original_prompt": source.get("original_prompt", ""),
            **{key: annotations[key] for key in ANNOTATION_FIELDS if key in annotations},
            "annotation_gaps": annotation_gaps(shots, measured["content_duration"]),
            "source_start": segment["start"], "source_end": segment["end"],
            "source_start_frame": segment["source_start_frame"], "source_end_frame": segment["source_end_frame"],
            "content_duration": measured["content_duration"], "duration": frames / FPS,
            "duration_bucket": bucket,
            "width": width, "height": height, "num_frames": frames, "fps": FPS,
            "visual_tokens": ((frames - 5) // 17 * 5 + 2) * (height // 32) * (width // 32),
            "has_audio": measured["has_audio"], "media": measured,
            "provenance": source.get("provenance", {}), "source_video": str(video),
            "shot_timing_origin": timing_origin, "shot_timing_audit": audit,
        }
        if dataset == "cinedance":
            readable = render_cinedance_excerpt(sample)
            sample["source_prompt"] = source.get("original_prompt", "")
            sample["original_prompt"] = readable
            sample["caption_frames"] = []
        else:
            sample["caption_frames"] = []
            readable = "\n".join(f"Shot {i} [{s['start']:.3f}s-{s['end']:.3f}s]: {s.get('text', s.get('detailed_caption', ''))}" for i, s in enumerate(shots, 1))
        atomic_json(directory / "annotations.json", sample)
        (directory / "shots.txt").write_text(readable + "\n")
        prepared.append(sample)
    atomic_json(cache, prepared)
    return prepared, None if prepared else "no_complete_av_clips"


def rewrite_task(sample, mode, manual, rewriter):
    task = sample["task"]
    path = Path(sample["directory"]) / f"rewrite_{task}.json"
    sample_key = digest(sample)
    if mode == "manual":
        task_key = f"{sample['key']}/{task}"
        body = manual[task_key] if task_key in manual else manual[sample["key"]]
        if sample["dataset"] == "cinedance":
            body = finalize_rewrite(body, sample)
        else:
            body = validate_rewrite(body, sample["shots"], sample["family"] == "ref2av")
        provenance = {"provider": "assistant_manual", "input_sha256": digest(body)}
        config_key = digest([mode, PROMPT_SCHEMA_VERSION, body])
    else:
        config_key = rewriter.cache_identity(sample)
        if path.exists():
            saved = json.loads(path.read_text())
            if (saved["input_sha256"], saved["rewrite_config_sha256"]) == (sample_key, config_key):
                return saved["rewrite"], saved["provenance"]
        body, provenance = rewriter.rewrite(sample)
    atomic_json(path, {"input_sha256": sample_key, "rewrite_config_sha256": config_key,
                       "rewrite": body, "provenance": provenance})
    return body, provenance


def rewrite_record(sample, mode, manual, rewriter):
    if sample["dataset"] == "cinedance":
        # Clip boundaries can be cached independently of improvements to the annotation renderer.
        excerpt = render_cinedance_excerpt(sample)
        sample = {**sample, "original_prompt": excerpt}
        (Path(sample["directory"]) / "shots.txt").write_text(excerpt + "\n")
    for asset in media_inputs(sample):
        if asset and not Path(asset).is_file():
            raise FileNotFoundError(f"Prepared asset missing: {asset}. Rerun the media stage.")
    if not sample["has_audio"]:
        raise ValueError("AV manifest requires an audio stream")
    records = []
    tasks = ["ref2av"] if sample["family"] == "ref2av" else ["t2av", "i2av"]
    for task in tasks:
        request = {**sample, "task": task}
        body, provenance = rewrite_task(request, mode, manual, rewriter)
        prompt = render_prompt(body, sample["shots"], task, show_intervals=True)
        prompt_path = Path(sample["directory"]) / f"prompt_{task}.txt"
        prompt_path.write_text(prompt)
        records.append({
            "sample_id": sample["asset_id"] + "_" + task, "asset_id": sample["asset_id"],
            "dataset": sample["dataset"], "source_id": sample["source_id"], "task": task, "split": source_split(sample),
            "width": sample["width"], "height": sample["height"], "num_frames": sample["num_frames"], "fps": FPS,
            "duration": sample["duration"], "content_duration": sample["content_duration"],
            "duration_bucket": sample["duration_bucket"], "visual_tokens": sample["visual_tokens"],
            "prompt": {"original": sample.get("source_prompt", sample["original_prompt"]),
                       "window": sample.get("window_caption", sample["original_prompt"]), "enhanced": prompt},
            "window_caption_path": (str(Path(sample["directory"]) / "window_caption.json") if "window_caption" in sample
                                    else str(Path(sample["directory"]) / "shots.txt") if sample["dataset"] == "cinedance" else None),
            "prompt_variant": "enhanced", "training_prompt": prompt, "prompt_path": str(prompt_path),
            "condition": None, "condition_prompt": None,
            "image": sample["first_frame"] if task == "i2av" else None,
            "source_image": sample["source_image"],
            "reference_images": sample["reference_images"] if task == "ref2av" else [],
            "teacher_video": sample["video"], "teacher_video_info": sample["media"],
            "teacher_video_latent": None, "teacher_audio_latent": None,
            "teacher_prompt": None, "teacher_latent_prompt": None,
            "teacher_model": sample["provenance"].get("model"), "teacher_origin": sample["dataset"],
            "target": None, "quality": None,
            **{key: sample[key] for key in ANNOTATION_FIELDS if key in sample},
            "annotation_gaps": sample["annotation_gaps"],
            "source_start": sample["source_start"], "source_end": sample["source_end"],
            "source_start_frame": sample["source_start_frame"], "source_end_frame": sample["source_end_frame"],
            "padding": sample["media"]["padding"], "has_audio": sample["has_audio"],
            "caption_provenance": provenance, "shot_timing_audit": sample.get("shot_timing_audit"),
            "provenance": {"source": sample["provenance"], "source_video": sample["source_video"],
                           "shot_timing_origin": sample["shot_timing_origin"],
                           "conditioning_origin": "references_from_source" if task == "ref2av" else "processed_first_frame" if task == "i2av" else "text_only_view",
                           "caption_is_generation_prompt": False},
        })
    return records


def media_results(pool, sources, root, max_pixels, workers):
    sources = iter(sources)
    pending = {}
    while True:
        for source in islice(sources, workers - len(pending)):
            future = pool.submit(prepare_record, source, root, max_pixels)
            pending[future] = source
        if not pending:
            return
        ready, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in ready:
            yield pending.pop(future), future


def run_media(sources, args, *, result_root=None):
    if args.devices:
        selected = [device.strip() for device in args.devices.split(",")]
    else:
        import torch
        selected = [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]
    gpu_devices = [device for device in selected if device.startswith("cuda")]
    devices = selected + gpu_devices * (getattr(args, "media_workers_per_gpu", 1) - 1)
    context = multiprocessing.get_context("spawn")
    next_worker = context.Value("L", 0)
    samples, errors, skipped = [], [], []
    print(f"Preparing {len(sources)} sources on {', '.join(selected)} with {len(devices)} media workers", flush=True)
    with ProcessPoolExecutor(max_workers=len(devices), mp_context=context,
                             initializer=initialize_worker, initargs=(devices, next_worker)) as pool:
        for source, future in media_results(pool, sources, str(args.root), args.max_pixels, len(devices)):
            try:
                batch, reason = future.result()
                if reason:
                    row = {"stage": "media", "source_id": source["source_id"], "skip_reason": reason}
                    skipped.append(row)
                    print(json.dumps(row, ensure_ascii=False), flush=True)
                    continue
                samples.extend(batch)
                print(json.dumps({"stage": "media", "source_id": source["source_id"], "segments": len(batch)}, ensure_ascii=False), flush=True)
            except (ImportError, BrokenProcessPool):
                raise
            except Exception as error:
                errors.append({"stage": "media", "source_id": source["source_id"], "error": str(error)})
                print(json.dumps(errors[-1], ensure_ascii=False), flush=True)
    samples.sort(key=lambda s: s["key"])
    publish_media(result_root or args.root, samples, errors, skipped)
    return samples, errors, skipped


def publish_media(root, samples, errors, skipped):
    work = root / ".pipeline"
    (work / "captioned.jsonl").unlink(missing_ok=True)
    (work / "caption_report.json").unlink(missing_ok=True)
    (root / "logs" / "caption_errors.jsonl").unlink(missing_ok=True)
    write_records(work / "prepared.jsonl", samples)
    atomic_json(work / "media_version.json", PIPELINE_VERSION)
    write_records(root / "logs" / "media_errors.jsonl", errors)
    write_records(root / "logs" / "media_skipped.jsonl", skipped)


def parse_parts(value):
    if "-" in value:
        start, end = map(int, value.split("-"))
        return list(range(start, end + 1))
    return [int(p) for p in value.split(",")]


def prepared_path(root):
    work = root / ".pipeline"
    stamp = work / "media_version.json"
    if not stamp.is_file() or read_records(stamp) != PIPELINE_VERSION:
        raise ValueError("Run --stage preprocess to prepare clips with the current segmentation format.")
    return work / "prepared.jsonl"


def read_prepared(root):
    return read_records(prepared_path(root))


def run_captions(samples, total_prepared, args, errors):
    from .omni_caption import caption_samples

    samples = caption_samples(samples, args, errors)
    publish_captions(args.root, samples, total_prepared, len(samples), errors)
    return samples


def publish_captions(root, samples, total_prepared, captioned, errors):
    work = root / ".pipeline"
    atomic_json(work / "caption_report.json", {"media_version": PIPELINE_VERSION, "prepared": total_prepared,
                                               "selected": total_prepared, "captioned": captioned})
    write_records(root / "logs" / "caption_errors.jsonl", [e for e in errors if e["stage"] == "caption"])
    write_records(work / "captioned.jsonl", samples)
    print(f"Stage 2: {captioned} of {total_prepared} clips ready in {work / 'captioned.jsonl'}", flush=True)


def load_rewrite_inputs(args, *, stream=False):
    work = args.root / ".pipeline"
    handoff = work / "captioned.jsonl"
    if handoff.is_file():
        report = read_records(work / "caption_report.json")
        if report["media_version"] != PIPELINE_VERSION:
            raise ValueError("Run --stage preprocess to update the stage 2 clips and captions.")
        return (iter_jsonl(handoff) if stream else read_records(handoff)), report["prepared"]
    samples = read_prepared(args.root)
    total = len(samples)
    if args.prompt_mode == "manual":
        return samples, total

    # Earlier releases published the per-clip stage 2 results without a combined handoff.
    for sample in samples:
        if sample["dataset"] == "cinedance":
            continue
        sidecar = Path(sample["directory"]) / "window_caption.json"
        saved = read_records(sidecar) if sidecar.is_file() else {}
        if saved.get("asset_id") != sample["asset_id"] or "caption" not in saved:
            raise ValueError(f"Missing stage 2 caption for {sample['key']}. Run --stage preprocess or --stage caption.")
        sample["window_caption"] = saved["caption"]
        sample["caption_frames"] = saved["caption_frames"]
    return samples, total


def rewrite_samples(samples, args, manual, rewriter, workers, errors, stack):
    queues = {family: iter([s for s in samples if s["family"] == family]) for family in workers}
    pools = {family: stack.enter_context(ThreadPoolExecutor(max_workers=count)) for family, count in workers.items()}
    pending = {}
    for family, count in workers.items():
        for _ in range(count):
            sample = next(queues[family], None)
            if sample is None:
                break
            pending[pools[family].submit(rewrite_record, sample, args.prompt_mode, manual, rewriter)] = sample
    records = []
    while pending:
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            sample = pending.pop(future)
            try:
                records.extend(future.result())
                print(json.dumps({"stage": "prompt", "key": sample["key"], "status": "complete"}, ensure_ascii=False), flush=True)
            except Exception as error:
                errors.append({"stage": "prompt", "key": sample["key"], "error": str(error)})
                print(json.dumps(errors[-1], ensure_ascii=False), flush=True)
            family = sample["family"]
            following = next(queues[family], None)
            if following is not None:
                pending[pools[family].submit(rewrite_record, following, args.prompt_mode, manual, rewriter)] = following
    return records


def source_split(sample):
    # Multiple benchmark renders of one prompt, or excerpts of one MiraData video, stay together.
    if (sample.get("shot_timing_audit") or {}).get("review_required"):
        return "review"
    origin = sample["provenance"]
    group = origin.get("prompt_uid") or origin.get("source_url") or sample["source_id"]
    bucket = int(digest([sample["dataset"], group])[:8], 16) % 100
    return "validation" if bucket == 0 else "train"


def write_manifests(root, records):
    """Write each training row once to its split and the canonical manifest."""
    families = {task: family for family, tasks in FAMILY_TASKS.items() for task in tasks}
    # ExitStack closes in reverse order. Publish the canonical manifest last.
    paths = {None: root / "dataset.json"}
    paths.update({(family, split): root / f"{family}_dataset" / name
                  for family in FAMILY_TASKS for split, name in SPLIT_FILES.items()})
    with ExitStack() as stack:
        handles = {}
        for key, path in paths.items():
            handles[key] = stack.enter_context(atomic_text_output(path))
            handles[key].write("[")
        populated = set()
        for row in records:
            data = json.dumps(row, ensure_ascii=False)
            for key in (None, (families[row["task"]], row["split"])):
                handles[key].write((",\n" if key in populated else "\n") + data)
                populated.add(key)
        for handle in handles.values():
            handle.write("\n]\n")


def _published_task_rows(root):
    canonical = root / "dataset.json"
    if canonical.is_file():
        yield from iter_manifest(canonical)
        return
    found = False
    for family, tasks in FAMILY_TASKS.items():
        for split, name in SPLIT_FILES.items():
            path = root / f"{family}_dataset" / name
            if not path.is_file():
                continue
            found = True
            for row in iter_manifest(path):
                # Older manifests use the file itself as the split label.
                row.setdefault("split", split)
                if row["task"] not in tasks or row["split"] != split:
                    raise ValueError(f"{row['sample_id']} has a task or split inconsistent with {path}")
                yield row
    if not found:
        raise FileNotFoundError(f"No rewritten task manifests in {root}. Run --stage rewrite first.")


def iter_rewritten_records(root, *, keep_fingerprinted_scores=False):
    """Read published task prompts in order, including held-out and review records."""
    for row in _published_task_rows(root):
        saved = row.get("quality")
        if not (keep_fingerprinted_scores and isinstance(saved, dict) and saved.get("fingerprint")):
            row["quality"] = None
        yield row


def load_rewritten_records(root):
    return list(iter_rewritten_records(root))


class ScoreErrors:
    """Append per-row errors as they arrive without retaining them until publication."""
    def __init__(self, path):
        self.output = atomic_text_output(path)
        self.count = 0

    def __enter__(self):
        self.handle = self.output.__enter__()
        return self

    def append(self, error):
        self.handle.write(json.dumps(error, ensure_ascii=False) + "\n")
        self.count += 1

    def __exit__(self, *exc):
        return self.output.__exit__(*exc)


def publish_score_errors(root, paths=None):
    logs = root / "logs"
    scores = logs / "score_errors.jsonl"
    if paths is not None:
        write_records(scores, (entry for path in paths for entry in iter_jsonl(path)))
    combined = logs / "errors.jsonl"
    score_count = total = 0
    with atomic_text_output(combined) as handle:
        if combined.is_file():
            for entry in iter_jsonl(combined):
                if entry["stage"] != "score":
                    handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    total += 1
        with scores.open(encoding="utf-8") as current:
            for line in current:
                handle.write(line)
                score_count += 1
    return score_count, total + score_count


def publish_scores(root, records, started):
    rows = scored = 0
    total_score = 0.0

    def counted():
        nonlocal rows, scored, total_score
        for row in records:
            rows += 1
            if row["quality"] is not None:
                scored += 1
                total_score += row["quality"]["score"]
            yield row

    write_manifests(root, counted())
    print(f"Stage 4: {scored}/{rows} prompts scored in {root / 'dataset.json'}", flush=True)
    return {"task_prompts": rows, "scored": scored, "unscored": rows - scored,
            "mean_score": round(total_score / scored, 3) if scored else None,
            "elapsed_seconds": round(time.monotonic() - started, 2)}


def score_published(args, summary, pipeline_started=None):
    from .omni_score import iter_scored_records

    started = time.monotonic()
    with ScoreErrors(args.root / "logs" / "score_errors.jsonl") as errors:
        published = iter_rewritten_records(args.root, keep_fingerprinted_scores=True)
        rows = iter_scored_records(published, args, errors)
        summary["scoring"] = publish_scores(args.root, rows, started)
    score_errors, summary["errors"] = publish_score_errors(args.root)
    summary["manifest_records"] = summary["scoring"]["task_prompts"]
    if pipeline_started is not None:
        summary["elapsed_seconds"] = round(time.monotonic() - pipeline_started, 2)
    atomic_json(args.root / "report.json", summary)
    return score_errors


def rewrite_local(samples, args, errors):
    from .local_rewriter import serve_local

    records = []
    for family in FAMILY_TASKS:
        family_samples = [sample for sample in samples if sample["family"] == family]
        if family_samples:
            print(f"Starting {family} prompt rewriting for {len(family_samples)} clips", flush=True)
            with ExitStack() as stack:
                rewriter, workers = stack.enter_context(serve_local(args, family))
                records.extend(rewrite_samples(family_samples, args, None, rewriter, workers, errors, stack))
            print(f"Released {family} vLLM replicas", flush=True)
    return records


def rewrite_batch(samples, args, errors):
    """Rewrite the selected local samples through their configured model backend."""
    if not samples:
        return []
    manual, rewriter = None, None
    if args.prompt_mode == "manual":
        if not args.manual_prompts:
            raise ValueError("--manual-prompts is required for manual mode")
        manual = json.loads(args.manual_prompts.read_text())
    elif args.prompt_mode == "api":
        if not args.api_model or not os.environ.get("TOKENHUB_API_KEY"):
            raise ValueError("Set TOKENHUB_API_KEY and TOKENHUB_MODEL to a model that supports image input and JSON output")
        guides = prepare_guides(args.root / ".pipeline" / "h3_guides")
        rewriter = TokenHubRewriter(guides, args.api_model, args.api_base_url)
    if args.prompt_mode == "local":
        records = rewrite_local(samples, args, errors)
    else:
        workers = {sample["family"]: args.api_workers for sample in samples}
        with ExitStack() as stack:
            records = rewrite_samples(samples, args, manual, rewriter, workers, errors, stack)
    return records


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--root", type=Path, required=True)
    result.add_argument("--num-nodes", type=int, default=1, help="GPU processing nodes sharing this corpus root")
    result.add_argument("--node-rank", type=int, default=0, help="Index of this node, starting at zero")
    result.add_argument("--node-start-timeout", type=float, default=1800,
                        help="Seconds to wait for the other nodes to join the stage")
    result.add_argument("--stage", choices=("all", "download", "preprocess", "media", "caption", "rewrite", "score"), default="all")
    result.add_argument("--sources", default="filmbench,goku,cinedance,miradata")
    result.add_argument("--cinedance-parts", default="0-10")
    result.add_argument("--local-manifest", type=Path)
    result.add_argument("--max-records-per-source", type=int)
    result.add_argument("--download-workers", type=int, default=DEFAULT_DOWNLOAD_WORKERS,
                        help="Number of parallel dataset file downloads (default: %(default)s)")
    result.add_argument("--miradata-limit", type=int, default=300, help="Maximum accepted MiraData source videos")
    result.add_argument("--delete-extracted-archives", action="store_true",
                        help="Remove a CineDance video tar after its full extraction")
    result.add_argument("--prefetch-models", action="store_true",
                        help="Also download the Omni and both H3 rewriter checkpoints on the download host")
    result.add_argument("--devices", help="Media devices, e.g. cuda:0,cuda:1 or cpu. Defaults to all visible GPUs.")
    result.add_argument("--media-workers-per-gpu", type=int, default=1,
                        help="Source videos to process concurrently on each GPU in the media stage (default: %(default)s)")
    result.add_argument("--max-pixels", type=int, default=MAX_PIXELS)
    result.add_argument("--prompt-mode", choices=("local", "api", "manual"), default="local")
    result.add_argument("--manual-prompts", type=Path)
    result.add_argument("--omni-model", default="Qwen/Qwen3-Omni-30B-A3B-Instruct")
    result.add_argument("--omni-base-url", help="Existing vLLM thinker endpoint ending in /v1")
    result.add_argument("--omni-moe-backend", choices=("triton", "auto"), default="triton",
                        help="Use Triton or let the local vLLM server select its MoE backend")
    result.add_argument("--omni-concurrency", type=int, default=4, help="Concurrent audiovisual jobs per Omni replica")
    result.add_argument("--rewriter-model-dir", type=Path)
    result.add_argument("--rewriter-gpus", help="Comma-separated CUDA indices within CUDA_VISIBLE_DEVICES")
    result.add_argument("--rewriter-quant", choices=("fp8", "bf16"), default="fp8")
    result.add_argument("--rewriter-concurrency", type=int, default=16, help="Concurrent requests per GPU")
    result.add_argument("--rewriter-max-tokens", type=int, default=4096)
    result.add_argument("--rewriter-base-port", type=int, default=0, help="First vLLM port or 0 for automatic ports")
    result.add_argument("--rewriter-start-timeout", type=float, default=900)
    result.add_argument("--vllm-python", type=Path, help="Python executable of the vLLM environment")
    result.add_argument("--api-workers", type=int, default=8)
    result.add_argument("--api-model", default=os.environ.get("TOKENHUB_MODEL"))
    result.add_argument("--api-base-url", default=os.environ.get("TOKENHUB_BASE_URL", "https://tokenhub.sensetime.com/v1"))
    return result


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if args.media_workers_per_gpu < 1:
        cli.error("--media-workers-per-gpu must be at least 1")
    if min(args.omni_concurrency, args.rewriter_concurrency, args.rewriter_max_tokens,
           args.api_workers, args.rewriter_start_timeout) <= 0:
        cli.error("Token, concurrency and timeout limits must be positive")
    args.root = args.root.expanduser().resolve()
    args.root.mkdir(parents=True, exist_ok=True)
    if args.num_nodes < 1 or not 0 <= args.node_rank < args.num_nodes or args.node_start_timeout <= 0:
        cli.error("Expected --num-nodes >= 1, 0 <= --node-rank < --num-nodes and a positive join timeout.")
    if args.num_nodes > 1:
        if args.stage not in ("preprocess", "caption", "rewrite", "score"):
            cli.error("Run download once, then use preprocess, caption, rewrite or score across the GPU nodes.")
        from .node_group import run_gpu_stage

        return run_gpu_stage(args)
    started = time.monotonic()
    if args.stage == "score":
        summary_path = args.root / "report.json"
        summary = read_records(summary_path) if summary_path.is_file() else {}
        score_errors = score_published(args, summary)
        print(json.dumps(summary["scoring"], indent=2), flush=True)
        return int(bool(score_errors))
    errors = []
    if args.stage in ("all", "download"):
        sources = download_sources(args)
    if args.stage == "download":
        if args.prefetch_models:
            from .local_rewriter import checkpoint_paths
            from .omni_server import omni_checkpoint

            print(f"Preparing Omni checkpoint {args.omni_model}", flush=True)
            print(f"Omni checkpoint: {omni_checkpoint(args.omni_model)}", flush=True)
            for family, path in checkpoint_paths(args.rewriter_model_dir or args.root / "models", FAMILY_TASKS).items():
                print(f"{family} rewriter checkpoint: {path}", flush=True)
        return 0
    if args.stage in ("all", "preprocess", "media"):
        if args.stage != "all":
            sources = read_records(args.local_manifest or args.root / "raw" / "sources.jsonl")
        samples, errors, skipped = run_media(sources, args)
        del sources
        if args.stage == "media":
            return int(bool(errors))
    elif args.stage == "caption":
        samples = read_prepared(args.root)
    else:
        error_path = args.root / "logs" / "media_errors.jsonl"
        skipped_path = args.root / "logs" / "media_skipped.jsonl"
        errors = read_records(error_path) if error_path.is_file() else []
        skipped = read_records(skipped_path) if skipped_path.is_file() else []
    if args.stage == "rewrite":
        samples, total_prepared = load_rewrite_inputs(args)
        caption_errors = args.root / "logs" / "caption_errors.jsonl"
        if caption_errors.is_file():
            errors.extend(read_records(caption_errors))
    else:
        total_prepared = len(samples)
        samples = run_captions(samples, total_prepared, args, errors)
        if args.stage in ("preprocess", "caption"):
            return int(bool(errors))

    rewrite_errors = []
    records = rewrite_batch(samples, args, rewrite_errors)
    errors.extend(rewrite_errors)
    # Publish the exact rewrite cohort before allocating the GPUs to the scorer.
    # An interrupted scoring wave can resume from these manifests on its own.
    records.sort(key=lambda row: row["sample_id"])
    write_manifests(args.root, records)
    print(f"Stage 3: {len(records)} rewritten task prompts in {args.root / 'dataset.json'}", flush=True)
    summary = {"prepared_video_assets": total_prepared, "selected_video_assets": len(samples), "manifest_records": len(records),
               "rewritten_video_assets": len({row["asset_id"] for row in records}),
               "split_records": {s: sum(r["split"] == s for r in records) for s in ("train", "validation", "review")},
               "task_counts": {t: sum(r["task"] == t for r in records) for t in ("t2av", "i2av", "ref2av")},
               "duration_buckets": {str(b): sum(s["duration_bucket"] == b for s in samples) for b in (4, 6, 8, 10, 12, 15)},
               "has_audio_assets": sum(s["has_audio"] for s in samples), "errors": len(errors),
               "skipped_sources": len(skipped),
               "elapsed_seconds": round(time.monotonic() - started, 2), "latent_caches_created": False}
    write_records(args.root / "logs" / "errors.jsonl", errors)
    atomic_json(args.root / "report.json", summary)
    if args.stage == "all":
        del records, samples, skipped, errors, rewrite_errors
        score_published(args, summary, started)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return int(bool(rewrite_errors if args.stage == "rewrite" else summary["errors"]))
