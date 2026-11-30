"""Pinned, resumable ingestion for the four public corpora.

This module deliberately does not import torch. Call ``prepare_sources`` before
starting GPU workers; they should consume its ``sources.jsonl``. ``max_records``
is a per-source limit. CineDance annotations are indexed in one SQLite database,
never extracted into hundreds of thousands of individual JSON files.
"""

from __future__ import annotations

import csv
import errno
import fcntl
import hashlib
import inspect
import json
import multiprocessing
import os
import re
import shutil
import socket
import sqlite3
import ssl
import tarfile
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
from itertools import islice
from pathlib import Path, PurePosixPath
from threading import Event, Thread
from typing import Iterator


REPOSITORIES = {
    "filmbench": "skylenage/FilmBench",
    "goku": "GokuScraper/seedance-2-prompts-datasets",
    "cinedance": "CineDance/CineDance_01",
    "miradata": "TencentARC/MiraData",
}
DEFAULT_REVISIONS = {
    "filmbench": "1ac4811a5553935c8c4ac56a55ecb2e3c9ee99b8",
    "goku": "66dacc5fd21062f9e078a6099b2ac817616a0717",
}
ALIASES = {"gokuscraper": "goku", "cinedance_01": "cinedance"}
ANNOTATION_PATH = "annotation/cinedance-annotation-part1.tar.gz"
SCHEMA_VERSION = 2
CINEDANCE_PART_COUNT = 150
LARGE_FILE_BYTES = 32 * 1024**2
TRANSFER_REPORT_SECONDS = 15
HUB_RETRY_DELAYS = (5, 10, 20, 40, 60)
DEFAULT_DOWNLOAD_WORKERS = 8


def _log(source, message):
    print(f"[download/{source}] {message}", flush=True)


def _hub_failure(error):
    """Extract a log-safe reason and decide if another Hub request could succeed."""
    import requests

    transport = (ConnectionError, TimeoutError, socket.gaierror, requests.ConnectionError,
                 requests.Timeout, requests.exceptions.ChunkedEncodingError)
    try:
        import httpx
    except ImportError:  # Hub 0.x uses requests.
        pass
    else:
        transport += (httpx.NetworkError, httpx.TimeoutException, httpx.ProxyError, httpx.RemoteProtocolError)

    chain = []
    exc = error
    while exc is not None and exc not in chain:
        chain.append(exc)
        exc = exc.__cause__ or exc.__context__
    for exc in chain:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status is not None:
            return f"HTTP {status}", status in (408, 429, 500, 502, 503, 504)
        if isinstance(exc, (ssl.SSLError, requests.exceptions.SSLError)) or "CERTIFICATE_VERIFY_FAILED" in str(exc):
            return "TLS certificate or SSL error", False
        if type(exc).__name__ == "OfflineModeIsEnabled":
            return "Hugging Face offline mode is enabled", False
    for exc in reversed(chain):
        if isinstance(exc, OSError) and exc.errno is not None:
            network = isinstance(exc, transport) or exc.errno in (
                errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ENETDOWN, errno.EHOSTDOWN, errno.EPIPE,
            )
            reason = "DNS lookup failed" if isinstance(exc, socket.gaierror) else os.strerror(exc.errno)
            return f"{reason} (errno {exc.errno})", network
        if isinstance(exc, transport):
            return f"network transport error ({type(exc).__name__})", True
        # Some Hub 1.x versions close their shared HTTPX client after a connect
        # failure, then reuse the closed client for their own internal retry.
        if isinstance(exc, RuntimeError) and str(exc) == "Cannot send a request, as the client has been closed.":
            return "Hub HTTP client closed during the request", True
    return type(error).__name__, False


def _hub_request(name, label, call, *args, **kwargs):
    for attempt in range(len(HUB_RETRY_DELAYS) + 1):
        try:
            return call(*args, **kwargs)
        except Exception as error:
            reason, retry = _hub_failure(error)
            if not retry or attempt == len(HUB_RETRY_DELAYS):
                raise RuntimeError(f"{label} failed: {reason}") from None
            delay = HUB_RETRY_DELAYS[attempt]
            _log(name, f"{label}: {reason}. Retry {attempt + 1}/{len(HUB_RETRY_DELAYS)} in {delay}s")
            time.sleep(delay)


class _DownloadBytes:
    """Line-oriented progress for Hub HTTP, Xet file reconstruction and MiraData."""

    def __init__(self, desc, total=None, initial=0, **kwargs):
        self.label = "Hub file" if "://" in desc else desc
        self.total = total
        self.n = initial
        self.postfix = ""
        self.closed = False
        self.last = time.monotonic()
        if initial:
            self.report()

    def report(self):
        total = f" / {self.total:,} B ({100 * self.n / self.total:.1f}%)" if self.total else ""
        rate = f" · {self.postfix}" if self.postfix else ""
        _log("transfer", f"{self.label}: {int(self.n):,} B{total}{rate}")

    refresh = report

    def set_postfix_str(self, s="", refresh=True):
        self.postfix = s.strip()
        if refresh:
            self.refresh()

    def update(self, increment):
        self.n += increment
        now = time.monotonic()
        if now - self.last >= TRANSFER_REPORT_SECONDS:
            self.report()
            self.last = now

    def __enter__(self):
        return self

    def close(self):
        if not self.closed:
            self.closed = True
            self.report()

    def __exit__(self, *_):
        self.close()


def _partial_bytes(directories, etag):
    """Count allocated bytes for this immutable blob only; sparse logical size can be misleading."""
    size = 0
    for directory in directories:
        for path in directory.glob(f"*{etag}.incomplete"):
            try:
                stat = path.stat()
            except FileNotFoundError:  # the Hub may rename it while this thread is looking
                continue
            size = max(size, min(stat.st_size, stat.st_blocks * 512))
    return size


@contextmanager
def _legacy_transfer(repo, relative, meta):
    """Older Hub clients have no per-download byte callback. Observe their local partial file."""
    from huggingface_hub import constants

    files = repo.root / "files"
    parent = Path(relative).parent
    hf_cache = Path(getattr(constants, "HF_HUB_CACHE", None) or constants.HUGGINGFACE_HUB_CACHE)
    directories = [files / ".cache/huggingface/download" / parent, files / ".huggingface/download" / parent,
                   hf_cache / ("datasets--" + repo.repo_id.replace("/", "--")) / "blobs"]
    etag = meta.get("sha256") or meta["blob_id"]
    stop = Event()

    def report():
        while not stop.wait(TRANSFER_REPORT_SECONDS):
            size = _partial_bytes(directories, etag)
            _log(repo.name, f"{relative}: partial file allocated {size:,}/{meta['size']:,} B ({100*size/meta['size']:.1f}%) · waiting for Hub to finish")

    monitor = Thread(target=report, daemon=True)
    monitor.start()
    try:
        yield
    finally:
        stop.set()
        monitor.join()


def _json_write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    size = path.stat().st_size
    next_log = time.monotonic() + TRANSFER_REPORT_SECONDS
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
            if size >= LARGE_FILE_BYTES and time.monotonic() >= next_log:
                _log("checksum", f"{path.name}: SHA256 read {handle.tell():,}/{size:,} B")
                next_log = time.monotonic() + TRANSFER_REPORT_SECONDS
    return digest.hexdigest()


def _relative_path(value: str) -> str:
    """Reject paths that can escape a download/extraction root."""
    if not isinstance(value, str) or not value or "\\" in value or "\0" in value:
        raise ValueError("Expected a nonempty relative POSIX asset path")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or (path.parts and ":" in path.parts[0]):
        raise ValueError("Unsafe asset path: " + value)
    return str(path)


def _inside(root: Path, relative: str) -> Path:
    candidate = root / _relative_path(relative)
    # Existing symlinks, including parent-directory symlinks, cannot escape root.
    try:
        candidate.resolve().relative_to(root.resolve())
    except ValueError:
        raise ValueError("Asset path escapes its root: " + relative) from None
    return candidate


@contextmanager
def _preparation_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".prepare.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            _log("sources", f"Waiting for another source preparation in {root}")
            fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _field(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


class _Repository:
    """Keep metadata and downloads local to an immutable dataset revision."""

    def __init__(self, name: str, root: Path, revision: str | None = None, *, workers=DEFAULT_DOWNLOAD_WORKERS):
        self.name = name
        self.repo_id = REPOSITORIES[name]
        self.root = root / name
        self.downloaded = self.reused = 0
        self.workers = workers
        self.root.mkdir(parents=True, exist_ok=True)
        self.token = os.environ.get("HF_TOKEN") or None
        pin_path = self.root / "repository.json"
        saved = json.loads(pin_path.read_text()) if pin_path.exists() else {}
        requested = revision or saved.get("revision") or DEFAULT_REVISIONS.get(name) or "main"
        if saved and saved.get("repo_id") != self.repo_id:
            raise ValueError("Repository identity changed; use a different raw_root")
        if saved and saved.get("revision") != requested:
            raise ValueError("Repository revision changed; use a different raw_root to avoid mixing releases")
        metadata_path = self.root / "files.json"
        if saved and metadata_path.exists():
            self.revision = saved["revision"]
            self.files = json.loads(metadata_path.read_text(encoding="utf-8"))
            _log(name, f"Reused pinned index with {len(self.files):,} files at {metadata_path}")
            return
        _log(name, f"Reading repository file list for {self.repo_id}@{requested} into {metadata_path}")
        try:
            from huggingface_hub import HfApi
        except ImportError:
            raise RuntimeError("Install huggingface_hub to prepare remote datasets") from None
        info = _hub_request(name, f"Read index {self.repo_id}@{requested}", HfApi(token=self.token).dataset_info,
                            self.repo_id, revision=requested, files_metadata=True)
        self.revision = info.sha
        if not re.fullmatch(r"[0-9a-fA-F]{40,64}", self.revision or ""):
            raise ValueError("Hugging Face did not return an immutable commit SHA")
        self.files = {}
        for sibling in info.siblings:
            name_on_hub = _relative_path(sibling.rfilename)
            lfs = _field(sibling, "lfs") or {}
            self.files[name_on_hub] = {
                "size": _field(sibling, "size"),
                "sha256": _field(lfs, "sha256") or _field(lfs, "oid"),
                "blob_id": _field(sibling, "blob_id"),
            }
        _json_write(metadata_path, self.files)
        _json_write(pin_path, {"repo_id": self.repo_id, "revision": self.revision})
        _log(name, f"Pinned {len(self.files):,} files at revision {self.revision}")

    def metadata(self, relative: str) -> dict:
        relative = _relative_path(relative)
        if relative not in self.files:
            raise ValueError(f"Asset absent from pinned {self.name} metadata: {relative}")
        data = self.files[relative]
        if not isinstance(data.get("size"), int) or data["size"] <= 0:
            raise ValueError(f"Asset has missing/empty size in pinned metadata: {relative}")
        return data

    def content_key(self, relative: str) -> str:
        meta = self.metadata(relative)
        return "sha256:" + meta["sha256"] if meta.get("sha256") else "path:" + relative

    def download(self, relative: str, *, verify_hash: bool = False) -> Path:
        relative = _relative_path(relative)
        meta = self.metadata(relative)
        destination = _inside(self.root / "files", relative)
        if not destination.is_file() or destination.stat().st_size != meta["size"]:
            from huggingface_hub import hf_hub_download

            progress = {}
            monitor = nullcontext()
            large = meta["size"] >= LARGE_FILE_BYTES
            if large or self.downloaded == 0:
                _log(self.name, f"Fetching {relative} ({meta['size']:,} B) → {destination}")
            if large and "tqdm_class" in inspect.signature(hf_hub_download).parameters:
                progress["tqdm_class"] = _DownloadBytes
            elif large:
                monitor = _legacy_transfer(self, relative, meta)
            with monitor:
                downloaded = _hub_request(
                    self.name, f"Download {self.repo_id}/{relative}", hf_hub_download,
                    repo_id=self.repo_id, filename=relative, repo_type="dataset", revision=self.revision,
                    token=self.token, local_dir=str(self.root / "files"), force_download=destination.exists(),
                    **progress,
                )
            destination = Path(downloaded)
            self.downloaded += 1
        else:
            self.reused += 1
        if destination.stat().st_size != meta["size"]:
            raise ValueError("Downloaded asset size does not match pinned metadata: " + relative)
        if verify_hash and meta.get("sha256"):
            if meta["size"] >= LARGE_FILE_BYTES:
                _log(self.name, f"Verifying SHA256 for {relative} ({meta['size']:,} B)")
            if _sha256(destination) != meta["sha256"]:
                # A same-size corrupted file must not be silently reused forever.
                destination.unlink()
                raise ValueError("Downloaded asset SHA256 does not match pinned metadata; rerun to redownload: " + relative)
        if meta["size"] >= LARGE_FILE_BYTES:
            _log(self.name, f"File ready: {relative} ({meta['size']:,} B) → {destination}")
        return destination.resolve()

    def provenance(self, relative: str) -> dict:
        return {
            "repo_id": self.repo_id,
            "revision": self.revision,
            "repository_path": relative,
            "published_sha256": self.metadata(relative).get("sha256"),
            "download_validation": "pinned repository file size; metadata files additionally SHA256-checked",
        }


def _record(dataset: str, identifier: str, video: Path, prompt: str, task: str, references: list, provenance: dict) -> dict:
    return {
        "source_id": dataset + ":" + identifier,
        "dataset": dataset,
        "video": str(video.resolve()),
        "original_prompt": prompt,
        "task": task,
        "reference_images": [str(Path(path).resolve()) for path in references],
        "first_image": None,
        "shots": [],
        "characters": [],
        "transcript": [],
        "provenance": provenance,
    }


def _init_download_worker(repo):
    global _worker_repo
    _worker_repo = repo


def _download_asset(relative):
    # Each process owns its Hub client, retry loop and transfer counters.
    before = _worker_repo.downloaded
    path = _worker_repo.download(relative)
    return path, _worker_repo.downloaded - before


def _materialize_record(dataset, plan, resolve):
    identifier, video, prompt, task, references, provenance = plan
    return _record(dataset, identifier, resolve(video), prompt, task, [resolve(ref) for ref in references], provenance)


def _download_records(repo, plans):
    """Download distinct files in parallel; publish records in the source order."""
    if repo.workers == 1:
        for plan in plans:
            yield _materialize_record(repo.name, plan, repo.download)
        return

    pool = ProcessPoolExecutor(max_workers=repo.workers, mp_context=multiprocessing.get_context("spawn"),
                               initializer=_init_download_worker, initargs=(repo,))
    resolved, pending = {}, {}
    records = deque()

    def resolve(relative):
        if relative not in resolved:
            path, downloaded = pending.pop(relative).result()
            resolved[relative] = path
            repo.downloaded += downloaded
            repo.reused += 1 - downloaded
        return resolved[relative]

    try:
        for plan in plans:
            _, video, _, _, references, _ = plan
            for relative in (video, *references):
                if relative not in pending and relative not in resolved:
                    pending[relative] = pool.submit(_download_asset, relative)
            records.append(plan)
            if len(records) >= 2 * repo.workers:
                yield _materialize_record(repo.name, records.popleft(), resolve)
        while records:
            yield _materialize_record(repo.name, records.popleft(), resolve)
    finally:
        for job in pending.values():
            job.cancel()
        pool.shutdown()


def _csv_rows(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for line_number, row in enumerate(csv.DictReader(handle), 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed CSV record in {path.name} at row {line_number}")
            yield row


def _filmbench_field(*values):
    """The Chinese prompt CSV uses 无 for an absent reference field."""
    for value in values:
        text = (value or "").strip()
        if text and text != "无":
            return text
    return None


def _filmbench_jobs(repo: _Repository):
    prompts = {}
    for row in _csv_rows(repo.download("filmbench_prompts_zh.csv", verify_hash=True)):
        uid = row["uid"]
        if uid in prompts:
            raise ValueError("Duplicate FilmBench prompt uid: " + uid)
        prompts[uid] = row
    seen = set()
    video_index = repo.download("filmbench_videos.csv", verify_hash=True)
    _log(repo.name, f"Joined {len(prompts):,} prompts; selecting unique videos from {video_index}")
    for row in _csv_rows(video_index):
        uid = row["uid"]
        prompt_row = prompts.get(uid)
        if prompt_row is None:
            raise ValueError("FilmBench video has no Chinese prompt: " + uid)
        prompt = prompt_row["zh_prompt"].strip()
        if not prompt:
            raise ValueError("Empty FilmBench Chinese prompt: " + uid)
        if row["task"] != prompt_row["task"]:
            raise ValueError("FilmBench prompt/video task mismatch: " + uid)
        task = {"t2v": "t2av", "r2v": "ref2av"}.get(row["task"])
        if task is None:
            raise ValueError("Unsupported FilmBench task: " + row["task"])
        relative = _relative_path(row["video_path"])
        key = repo.content_key(relative)
        if key in seen:
            continue
        seen.add(key)
        refs = []
        reference_type = None
        if task == "ref2av":
            reference = _filmbench_field(row.get("image_path"), prompt_row.get("ref_image_path"), prompt_row.get("image_path"))
            if not reference:
                raise ValueError("FilmBench R2V record has no reference: " + uid)
            refs.append(reference)
            reference_type = _filmbench_field(prompt_row.get("reference_type"), row.get("reference_type"))
        provenance = repo.provenance(relative)
        provenance.update({
            "prompt_uid": uid, "model": row.get("model"),
            "prompt_field": "filmbench_prompts_zh.csv:zh_prompt",
            "original_task": row["task"], "task_basis": "published FilmBench task mapped to AV build view",
            "reference_type": reference_type,
            "audio_presence": "requires media probe", "deduplication": "published video SHA256, path fallback",
        })
        yield Path(relative).stem, relative, prompt, task, refs, provenance


def _filmbench(repo: _Repository, limit: int | None) -> Iterator[dict]:
    jobs = islice(_filmbench_jobs(repo), limit)
    yield from _download_records(repo, jobs)


def _goku_jobs(repo: _Repository, limit: int | None):
    groups = defaultdict(list)
    with repo.download("metadata.jsonl", verify_hash=True).open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            model = row.get("model_info") or {}
            if model.get("name") != "seedance" or str(model.get("version")) != "2.0":
                continue
            media = row.get("media") or {}
            relative = _relative_path(media.get("v") or row.get("file_name") or "")
            if relative not in repo.files and relative.endswith(".mp4") and relative[:-4] + ".webm" in repo.files:
                relative = relative[:-4] + ".webm"
            refs = media.get("ref_images") or []
            if not isinstance(refs, list) or not all(isinstance(item, str) for item in refs):
                raise ValueError(f"Goku media.ref_images is not a path list at metadata row {line_number}")
            for reference in refs:
                repo.metadata(reference)
            if not isinstance(row.get("raw_p"), str) or not row["raw_p"].strip():
                raise ValueError(f"Goku raw_p is missing at metadata row {line_number}")
            groups[repo.content_key(relative)].append((row, relative, refs, line_number))
    selected = min(limit, len(groups)) if limit is not None else len(groups)
    _log(repo.name, f"Found {len(groups):,} unique Seedance 2.0 videos; collecting {selected:,} plus their published reference images")
    for aliases in islice(groups.values(), limit):
        # Prefer an actual published conditioning set when byte-identical videos
        # appear under several metadata rows. Never merge conflicting prompts.
        row, relative, refs, line_number = max(aliases, key=lambda item: bool(item[2]))
        provenance = repo.provenance(relative)
        provenance.update({
            "metadata_id": row["id"], "metadata_line": line_number,
            "model_info": row["model_info"], "spec": row.get("spec", {}),
            "prompt_field": "metadata.jsonl:raw_p", "source_url": row.get("sourceLink"),
            "original_generation_task": None, "original_generation_task_unknown": True,
            "task_basis": "derived ref2av view from published refs" if refs else "derived t2av view; absent refs do not establish original T2V",
            "reference_semantics": "published reference images; no first-frame identity asserted",
            "audio_presence": "requires media probe",
            "deduplication": "published video SHA256, path fallback; prefer refs then metadata order",
            "duplicate_metadata": [
                {"id": alias[0]["id"], "video_path": alias[1], "metadata_line": alias[3],
                 "prompt_sha256": hashlib.sha256(alias[0]["raw_p"].encode()).hexdigest()}
                for alias in aliases
            ],
        })
        yield str(row["id"]), relative, row["raw_p"], "ref2av" if refs else "t2av", refs, provenance


def _goku(repo: _Repository, limit: int | None) -> Iterator[dict]:
    yield from _download_records(repo, _goku_jobs(repo, limit))


def _annotation_index(repo: _Repository) -> Path:
    destination = repo.root / "annotations.sqlite3"
    signature = {"revision": repo.revision, "file": ANNOTATION_PATH, "metadata": repo.metadata(ANNOTATION_PATH)}
    marker = repo.root / "annotations.complete.json"
    if destination.is_file() and marker.is_file() and json.loads(marker.read_text()) == signature:
        _log(repo.name, f"Reusing annotation index {destination}")
        return destination
    archive = repo.download(ANNOTATION_PATH, verify_hash=True)
    partial = destination.with_suffix(".sqlite3.tmp")
    if partial.exists():
        partial.unlink()
    connection = sqlite3.connect(str(partial))
    count = 0
    _log(repo.name, f"Indexing annotations from {archive.name} into {destination}")
    try:
        connection.execute("CREATE TABLE annotations (video_id TEXT PRIMARY KEY, member TEXT NOT NULL, payload TEXT NOT NULL)")
        with tarfile.open(archive, "r|gz") as handle:
            for member in handle:
                # Python <=3.12 otherwise retains every TarInfo even in stream
                # mode; the annotation release contains 240,488 members.
                handle.members.clear()
                _relative_path(member.name)
                if member.isdir():
                    continue
                if not member.isfile():
                    raise ValueError("Non-regular annotation tar member: " + member.name)
                if not member.name.lower().endswith(".json"):
                    continue
                stream = handle.extractfile(member)
                if stream is None:
                    raise ValueError("Unreadable annotation member: " + member.name)
                annotation = json.load(stream)
                identifier = str(annotation["video_id"])
                if identifier != PurePosixPath(member.name).stem:
                    raise ValueError("Annotation video_id does not match filename: " + member.name)
                connection.execute("INSERT INTO annotations VALUES (?, ?, ?)",
                                   (identifier, member.name, json.dumps(annotation, ensure_ascii=False)))
                count += 1
                if count % 2000 == 0:
                    connection.commit()
                    if count % 10000 == 0:
                        _log(repo.name, f"Indexed {count:,} annotations")
        if not count:
            raise ValueError("CineDance annotation archive contained no annotations")
        connection.commit()
    finally:
        connection.close()
    partial.replace(destination)
    _json_write(marker, signature)
    _log(repo.name, f"Indexed {count:,} annotations → {destination}")
    return destination


def _cinedance_record(repo: _Repository, video: Path, annotation: dict, relative: str, member: str) -> dict:
    visual = annotation.get("visual") or {}
    prompt = visual.get("detailed_description") or visual.get("brief_description") or ""
    provenance = repo.provenance(relative)
    provenance.update({
        "archive_member": member, "annotation_archive": ANNOTATION_PATH,
        "annotation_video_id": annotation["video_id"], "media": annotation.get("media") or {},
        "visual": visual, "scenes": annotation.get("scenes", []),
        "original_generation_task": None, "original_generation_task_unknown": True,
        "task_basis": "derived t2av training view from video and audiovisual annotations; no published task split",
        "prompt_field": "visual.detailed_description (caption, not an original generation prompt)",
        "deduplication": "unique annotation video_id and unique archive member; no perceptual deduplication",
    })
    record = _record("cinedance", str(annotation["video_id"]), video, prompt, "t2av", [], provenance)
    record["shots"] = [
        dict(shot, start=shot["start_sec"], end=shot["end_sec"],
             text=shot.get("detailed_caption") or shot.get("brief_caption") or "",
             audio=shot.get("audio_prompt") or "")
        for shot in annotation.get("shots", [])
    ]
    record["characters"] = annotation.get("characters", [])
    for key in ("scenes", "speakers", "audio", "audio_segments"):
        if key in annotation:
            record[key] = annotation[key]
    record["transcript"] = [
        dict(item, start=item["start_sec"], end=item["end_sec"])
        for item in annotation.get("transcript", [])
    ]
    return record


def _cinedance_paths(repo, part):
    return (f"video/cinedance-video-part{part:04d}.tar",
            repo.root / "extracted" / f"part{part:04d}.complete.jsonl")


def _prefetch_cinedance_tar(repo, pool, part, extraction_bytes):
    relative, index = _cinedance_paths(repo, part)
    if index.is_file() or _inside(repo.root / "files", relative).is_file():
        return None
    # Reserve space for both the current uncompressed tar's payload and the next
    # download. The next shard's ordinary download reports a missing/invalid entry.
    size = repo.files.get(relative, {}).get("size")
    if not size:
        return None
    if shutil.disk_usage(repo.root).free < extraction_bytes + size:
        _log(repo.name, f"Downloading {relative} after current extraction to conserve disk space")
        return None
    _log(repo.name, f"Prefetching {relative} ({size:,} B)")
    return pool.submit(repo.download, relative)


def _cinedance(repo: _Repository, parts: list[int], limit: int | None, keep_archives: bool) -> Iterator[dict]:
    from concurrent.futures import ThreadPoolExecutor

    connection = sqlite3.connect(str(_annotation_index(repo)))
    pool = ThreadPoolExecutor(max_workers=1) if limit is None and len(parts) > 1 and repo.workers > 1 else None
    next_download = None
    seen = set()
    emitted = 0
    try:
        for part_number, part in enumerate(parts, 1):
            current_download, next_download = next_download, None
            relative, completed_index = _cinedance_paths(repo, part)
            prefix = f"Shard {part_number}/{len(parts)} (part{part:04d})"
            _log(repo.name, f"{prefix} · {completed_index.parent / f'part{part:04d}'}")
            # A completed per-shard record index allows restarting after a later
            # shard fails without reopening earlier 39 GB tars (or redownloading
            # archives the user explicitly asked to remove).
            if completed_index.is_file():
                cached = [json.loads(line) for line in completed_index.read_text(encoding="utf-8").splitlines() if line.strip()]
                if all(Path(record["video"]).is_file() for record in cached):
                    _log(repo.name, f"{prefix}: reusing {len(cached):,} indexed videos")
                    for record in cached:
                        if record["provenance"]["media"].get("has_audio") is False:
                            continue
                        identifier = record["provenance"]["annotation_video_id"]
                        if identifier in seen:
                            raise ValueError("Duplicate CineDance video_id in selected archives: " + identifier)
                        seen.add(identifier)
                        yield record
                        emitted += 1
                        if limit is not None and emitted >= limit:
                            return
                    if not keep_archives:
                        retained = _inside(repo.root / "files", relative)
                        if retained.is_file():
                            retained.unlink()
                    continue
            archive = current_download.result() if current_download is not None else repo.download(relative)
            extraction_root = repo.root / "extracted" / f"part{part:04d}"
            part_records = []
            without_audio = reused = scanned = 0
            next_log = time.monotonic() + 15
            archive_size = archive.stat().st_size
            if pool is not None and part_number < len(parts):
                next_download = _prefetch_cinedance_tar(repo, pool, parts[part_number], archive_size)
            _log(repo.name, f"{prefix}: extracting {archive.name} ({archive_size:,} B) → {extraction_root}")
            with tarfile.open(archive, "r|") as handle:
                for member in handle:
                    handle.members.clear()
                    if time.monotonic() >= next_log:
                        _log(repo.name, f"{prefix}: scanned {member.offset:,}/{archive_size:,} B · {len(part_records):,} ready · {without_audio:,} without audio · {reused:,} on disk")
                        next_log = time.monotonic() + 15
                    safe_member = _relative_path(member.name)
                    if member.isdir():
                        continue
                    if not member.isfile():
                        raise ValueError("Non-regular video tar member: " + member.name)
                    if PurePosixPath(member.name).suffix.lower() not in {".mp4", ".webm", ".mov", ".mkv"}:
                        continue
                    identifier = PurePosixPath(member.name).stem
                    scanned += 1
                    if identifier in seen:
                        raise ValueError("Duplicate CineDance video_id in selected archives: " + identifier)
                    seen.add(identifier)
                    row = connection.execute("SELECT payload FROM annotations WHERE video_id = ?", (identifier,)).fetchone()
                    if row is None:
                        raise ValueError("CineDance video has no annotation: " + identifier)
                    annotation = json.loads(row[0])
                    if (annotation.get("media") or {}).get("has_audio") is False:
                        without_audio += 1
                        continue
                    destination = _inside(extraction_root, safe_member)
                    if not destination.is_file() or destination.stat().st_size != member.size:
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        temporary = destination.with_name(destination.name + ".tmp")
                        stream = handle.extractfile(member)
                        if stream is None:
                            raise ValueError("Unreadable video archive member: " + member.name)
                        with temporary.open("wb") as output:
                            shutil.copyfileobj(stream, output, length=8 * 1024 * 1024)
                        if temporary.stat().st_size != member.size:
                            raise ValueError("Incomplete extracted video: " + member.name)
                        temporary.replace(destination)
                    else:
                        reused += 1
                    record = _cinedance_record(repo, destination, annotation, relative, safe_member)
                    part_records.append(record)
                    yield record
                    emitted += 1
                    if limit is not None and emitted >= limit:
                        _log(repo.name, f"{prefix}: reached video limit {limit:,}; retaining partially traversed archive {archive}")
                        return
            completed_index.parent.mkdir(parents=True, exist_ok=True)
            temporary_index = completed_index.with_suffix(".jsonl.tmp")
            with temporary_index.open("w", encoding="utf-8") as output:
                for record in part_records:
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
            temporary_index.replace(completed_index)
            if not keep_archives:
                archive.unlink()
            archive_state = "archive retained" if keep_archives else "completed archive removed"
            _log(repo.name, f"{prefix} complete: {scanned:,} video members, {len(part_records):,} ready, {without_audio:,} without audio; {archive_state} · {completed_index}")
    finally:
        connection.close()
        if pool is not None:
            if next_download is not None:
                next_download.cancel()
            pool.shutdown()


def prepare_sources(
    sources: list[str], raw_root: Path, cinedance_parts: list[int], max_records: int | None = None,
    *, revisions: dict[str, str] | None = None, keep_archives: bool = True, miradata_limit: int = 300,
    download_workers: int = DEFAULT_DOWNLOAD_WORKERS,
) -> list[dict]:
    """Download selected sources, normalize records, and atomically publish JSONL.

    Select any of the 150 CineDance_01 parts. The default
    keeps downloaded archives. Explicit ``keep_archives=False`` removes each video
    tar after fully traversing it (never a partially consumed smoke-test tar).
    A smoke limit is per dataset and avoids downloading later CineDance shards.
    Hugging Face uses HF_TOKEN or the active Hub login.
    """
    root = Path(raw_root).expanduser().resolve()
    names = list(dict.fromkeys(ALIASES.get(name.lower(), name.lower()) for name in sources))
    unknown = set(names) - REPOSITORIES.keys()
    if unknown or not names:
        raise ValueError("Select at least one of filmbench, goku, cinedance, miradata; unknown: " + ", ".join(sorted(unknown)))
    parts = sorted(set(cinedance_parts))
    if any(type(part) is not int or not 0 <= part < CINEDANCE_PART_COUNT for part in parts):
        raise ValueError(f"CineDance_01 part indices must be integers 0 through {CINEDANCE_PART_COUNT - 1}")
    if "cinedance" in names and not parts:
        raise ValueError("At least one CineDance part is required")
    if max_records is not None and (type(max_records) is not int or max_records <= 0):
        raise ValueError("max_records must be a positive per-source integer or None")
    if download_workers < 1:
        raise ValueError("download_workers must be positive")
    if "miradata" in names and miradata_limit <= 0:
        raise ValueError("miradata_limit must be positive")
    revisions = revisions or {}
    configuration = {"schema_version": SCHEMA_VERSION, "sources": names, "cinedance_parts": parts,
                     "max_records_per_source": max_records, "requested_revisions": revisions,
                     "keep_archives": keep_archives, "miradata_limit": miradata_limit if "miradata" in names else None}
    manifest = root / "sources.jsonl"
    marker = root / "sources.complete.json"
    _log("sources", f"Preparing {', '.join(names)} at {root} · source manifest {manifest}")
    with _preparation_lock(root):
        if manifest.is_file() and marker.is_file() and json.loads(marker.read_text()) == configuration:
            records = []
            manifest_size = manifest.stat().st_size
            _log("sources", f"Checking cached media paths in {manifest} ({manifest_size:,} B)")
            next_log = time.monotonic() + 15
            with manifest.open("rb") as existing:
                for line in existing:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if any(not Path(path).is_file() for path in [record["video"], *record["reference_images"]]):
                        _log("sources", f"Missing cached asset for {record['source_id']}; resuming source preparation")
                        break
                    records.append(record)
                    if time.monotonic() >= next_log:
                        _log("sources", f"Checked {len(records):,} cached records ({existing.tell():,}/{manifest_size:,} B)")
                        next_log = time.monotonic() + 15
                else:
                    for name, count in Counter(row["dataset"] for row in records).items():
                        _log(name, f"Complete: {count:,} cached records at {root / name}")
                    _log("sources", f"Reusing {len(records):,} records → {manifest}")
                    return records
        # A previous completion marker must never describe an incomplete rebuild.
        if marker.exists():
            marker.unlink()
        records = []
        temporary = manifest.with_name(manifest.name + ".tmp")
        identifiers = set()
        with temporary.open("w", encoding="utf-8") as output:
            for number, name in enumerate(names, 1):
                _log(name, f"Source {number}/{len(names)} · up to {download_workers} download workers · {root / name}")
                repo = _Repository(name, root, revisions.get(name), workers=download_workers)
                before = len(records)
                next_log = time.monotonic() + 15
                if name == "miradata":
                    from .miradata import source_rows
                    iterator = source_rows(repo, min(miradata_limit, max_records) if max_records else miradata_limit)
                elif name == "cinedance":
                    iterator = _cinedance(repo, parts, max_records, keep_archives)
                else:
                    iterator = {"filmbench": _filmbench, "goku": _goku}[name](repo, max_records)
                try:
                    for record in iterator:
                        if record["source_id"] in identifiers:
                            raise ValueError("Duplicate source_id: " + record["source_id"])
                        identifiers.add(record["source_id"])
                        output.write(json.dumps(record, ensure_ascii=False) + "\n")
                        output.flush()
                        records.append(record)
                        count = len(records) - before
                        if count == 1 or count % 250 == 0 or time.monotonic() >= next_log:
                            _log(name, f"{count:,} source videos ready · latest {record['source_id']} · {repo.root}")
                            next_log = time.monotonic() + 15
                finally:
                    iterator.close()
                if len(records) == before:
                    raise ValueError("No usable records were produced for source: " + name)
                _log(name, f"Complete: {len(records) - before:,} source videos, {repo.downloaded:,} Hub files downloaded, {repo.reused:,} Hub file cache hits · {repo.root}")
        temporary.replace(manifest)
        _json_write(marker, configuration)
        _log("sources", f"Complete: {len(records):,} source videos → {manifest}")
    return records
