"""Import a bounded, audio-screened subset of the official MiraData v1 9K index."""

import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import requests

from .media import probe_video
from .sources import LARGE_FILE_BYTES, _DownloadBytes, _csv_rows, _json_write, _log, _record

INDEX_NAME = "miradata_v1_9k.csv"
DIRECT_HOSTS = {"videos.pexels.com", "videocdn.cdnpk.net", *(f"v{i}.cdnpk.net" for i in (1, 3, 6, 7))}
MAX_DOWNLOAD_BYTES = 256 * 1024**2
MIN_AUDIO_PEAK = -50


def source_seconds(stamp):
    hours, minutes, seconds = stamp.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def clip_interval(row):
    start, end = map(source_seconds, ast.literal_eval(row["timestamp"]))
    if not 0 <= start < end or end - start < 4:
        raise ValueError("invalid MiraData clip interval")
    return start, end


def ensure_public_url(url):
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname not in DIRECT_HOSTS or parsed.username or parsed.password:
        raise ValueError("not a supported MiraData direct video URL")


def download_video(url, destination, label="MiraData video"):
    ensure_public_url(url)
    with requests.get(url, stream=True, timeout=(15, 30)) as response:
        response.raise_for_status()
        if any(urlsplit(item.url).scheme != "https" for item in [*response.history, response]):
            raise ValueError("MiraData returned a non-HTTPS video redirect")
        size = int(response.headers.get("Content-Length") or 0)
        if size > MAX_DOWNLOAD_BYTES:
            raise ValueError("MiraData video exceeds the download size limit")
        progress = _DownloadBytes(f"MiraData {label}", size) if size >= LARGE_FILE_BYTES else None
        with destination.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=512 * 1024):
                handle.write(chunk)
                if progress:
                    progress.update(len(chunk))
                elif not size and handle.tell() >= LARGE_FILE_BYTES:
                    progress = _DownloadBytes(f"MiraData {label}", initial=handle.tell())
                if handle.tell() > MAX_DOWNLOAD_BYTES:
                    raise ValueError("MiraData video exceeds the download size limit")
        if progress:
            progress.report()


def audio_peak(video):
    proc = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-threads", "2",
                           "-i", str(video), "-map", "0:a:0", "-af", "volumedetect", "-f", "null", "-"],
                          check=True, text=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    match = re.search(r"max_volume: (-?[\d.]+|[-+]?inf) dB", proc.stderr)
    if not match:
        raise ValueError("No decodable audio samples")
    return float(match.group(1))


def clip_video(row, destination, source=None):
    """Save the original annotated interval and reject missing or silent audio."""
    start, end = clip_interval(row)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        temporary = Path(temporary)
        if source is None:
            source = temporary / "download.mp4"
            download_video(row["video_url"], source, row["clip_id"])
        original = probe_video(source)
        if not original["has_audio"]:
            raise ValueError("missing_audio_stream")
        if original["duration"] + .08 < end:
            raise ValueError("source video ends before the recorded clip")
        output = temporary / "clip.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-threads", "2", "-ss", f"{start:.6f}",
                        "-i", str(source), "-t", f"{end - start:.6f}", "-map", "0:v:0", "-map", "0:a:0",
                        "-vf", "setsar=1", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                        "-threads", "2", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(output)],
                       check=True, capture_output=True)
        peak = audio_peak(output)
        if peak <= MIN_AUDIO_PEAK:
            raise ValueError("silent_audio")
        output.replace(destination)
    return peak


def source_rows(repo, limit):
    index = repo.download(INDEX_NAME, verify_hash=True)
    rows = {}
    indexed = 0
    for row in _csv_rows(index):
        indexed += 1
        if urlsplit(row["video_url"]).hostname not in DIRECT_HOSTS or not row["short_caption"].strip():
            continue
        start, end = clip_interval(row)
        key = (row["video_url"], start, end)
        rows.setdefault(key, row)
    ordered = sorted(rows.values(), key=lambda row: hashlib.sha256(row["clip_id"].encode()).digest())
    candidates = iter(ordered[:max(100, 8 * limit)])
    audit_file = repo.root / "download_audit.jsonl"
    cache_dir = repo.root / "clips"
    _log(repo.name, f"Read {indexed:,} CSV rows, {len(ordered):,} unique supported clips; testing up to {min(len(ordered), max(100, 8*limit)):,} for {limit:,} with audible audio · clips {cache_dir} · audit {audit_file}")

    def prepare(row):
        identifier = row["clip_id"]
        key = hashlib.sha256(json.dumps([row["video_url"], row["timestamp"]]).encode()).hexdigest()[:24]
        destination = cache_dir / f"{key}.mp4"
        stamp = destination.with_suffix(".json")
        skipped = destination.with_suffix(".skip.json")
        if skipped.is_file():
            return {**json.loads(skipped.read_text()), "cached": True}, None
        try:
            cached = destination.is_file() and stamp.is_file()
            if cached:
                peak = json.loads(stamp.read_text())["peak_dbfs"]
            else:
                peak = clip_video(row, destination)
                _json_write(stamp, {"peak_dbfs": peak})
        except (requests.RequestException, OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
            reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            decision = {"clip_id": identifier, "status": "skipped", "reason": reason}
            if reason in {"missing_audio_stream", "silent_audio"}:
                _json_write(skipped, decision)
            return decision, None
        original = "\n".join(dict.fromkeys(x for x in (row["short_caption"].strip(), row["dense_caption"].strip()) if x))
        start, end = clip_interval(row)
        provenance = {**repo.provenance(INDEX_NAME), "clip_id": identifier, "source_url": row["video_url"],
                      "source_platform": row["source"], "source_start": start, "source_end": end,
                      "audio_peak_dbfs": peak, "audio_caption_available": False,
                      "task_basis": "derived T2AV and first-frame I2AV from original video"}
        return {"clip_id": identifier, "status": "accepted", "peak_dbfs": peak, "cached": cached}, _record(
            repo.name, identifier, destination, original, "t2av", [], provenance
        )

    emitted = 0
    inspected = cache_hits = 0
    rejected = Counter()
    next_log = time.monotonic() + 15
    with audit_file.open("w") as audit, ThreadPoolExecutor(max_workers=repo.workers) as pool:
        while emitted < limit:
            batch = list(islice(candidates, min(repo.workers, limit - emitted)))
            if not batch:
                break
            for decision, record in pool.map(prepare, batch):
                audit.write(json.dumps(decision) + "\n")
                audit.flush()
                inspected += 1
                cache_hits += bool(decision.get("cached"))
                if record:
                    emitted += 1
                else:
                    rejected[decision["reason"]] += 1
                if inspected == 1 or inspected % 25 == 0 or time.monotonic() >= next_log:
                    _log(repo.name, f"Checked {inspected:,} candidates, {emitted:,}/{limit:,} accepted, {inspected-emitted:,} skipped, {cache_hits:,} cache hits · latest {decision['clip_id']} {decision['status']}")
                    next_log = time.monotonic() + 15
                if record:
                    yield record
    _log(repo.name, f"Finished {inspected:,} checks, {emitted:,}/{limit:,} accepted, {cache_hits:,} cache hits; skip reasons {dict(rejected)} · {audit_file}")
