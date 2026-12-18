"""Standalone musicdl worker. Run with the optional downloader Python in a private cwd."""

import json
import os
import re
import resource
import signal
import sys
import tempfile
import unicodedata
from pathlib import Path
from urllib.parse import urlsplit

MAX_FILE_BYTES = 512 * 1024 * 1024
RANGE_BYTES = 512 * 1024
DOWNLOAD_MARKER = ".downloading"
DOMESTIC_MUSIC_SOURCES = ("MiguMusicClient", "BodianMusicClient", "KuwoMusicClient")
MUSIC_SOURCES = (*DOMESTIC_MUSIC_SOURCES, "JooxMusicClient")


def default_music_sources(title: str) -> tuple[str, ...]:
    # Kana or Hangul can occur alongside Han characters; digits and punctuation do not identify a language.
    letters = [unicodedata.name(ch, "") for ch in unicodedata.normalize("NFKC", title) if ch.isalpha()]
    has_kana_or_hangul = any(name.startswith(("HIRAGANA ", "KATAKANA ", "HANGUL ")) for name in letters)
    if has_kana_or_hangul or (letters and all(name.startswith("LATIN ") for name in letters)):
        return MUSIC_SOURCES
    return DOMESTIC_MUSIC_SOURCES


def _limit_file_size(limit):
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    limit = min(value for value in (limit, soft, hard) if value != resource.RLIM_INFINITY)
    resource.setrlimit(resource.RLIMIT_FSIZE, (limit, hard))
    # Let oversized writes raise EFBIG so the worker can report a download failure.
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)


def _key(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _error(reason):
    return {"status": "error", "reason": reason}


def _query_text(value):
    # musicdl incorporates the search keyword into a working directory name.
    return isinstance(value, str) and len(value) <= 160 and not any(char in "/\\" or unicodedata.category(char) == "Cc" for char in unicodedata.normalize("NFKC", value))


def _read_range(provider, song, start, expected_total, validator):
    end = min(start + RANGE_BYTES, expected_total or MAX_FILE_BYTES) - 1
    headers = dict(song.default_download_headers or provider.default_download_headers)
    headers.update({"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    if validator:
        headers["If-Range"] = validator
    for attempt in range(2):
        try:
            response = provider.get(
                song.download_url,
                headers=headers,
                cookies=song.default_download_cookies or provider.default_download_cookies,
                stream=True,
                timeout=(8, 20),
            )
            if response is None:
                raise OSError("range request failed")
            with response:
                response.raise_for_status()
                span = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                if response.status_code != 206 or not span or response.headers.get("Content-Encoding", "identity").lower() != "identity":
                    raise ValueError("not a byte range")
                first, last, total = map(int, span.groups())
                if not 0 < total <= MAX_FILE_BYTES or (expected_total and total != expected_total):
                    raise ValueError("unexpected resource size")
                if first != start or last != min(end, total - 1):
                    raise ValueError("unexpected byte range")
                length = last - first + 1
                if int(response.headers.get("Content-Length", length)) != length:
                    raise ValueError("unexpected range length")
                tag = response.headers.get("ETag", "")
                version = tag if tag.startswith('"') and tag.endswith('"') else response.headers.get("Last-Modified")
                if (validator and version != validator) or (last + 1 < total and not version):
                    raise ValueError("unverified media version")
                block = bytearray()
                for part in response.iter_content(64 * 1024):
                    if len(block) + len(part) > length:
                        raise ValueError("oversized range")
                    block.extend(part)
                if len(block) != length:
                    raise OSError("truncated range")
                return block, total, version
        except ValueError:
            raise
        except Exception:
            if attempt == 1:
                raise


def _download_ranges(provider, song, path, total):
    url = getattr(song, "download_url", None)
    if getattr(song, "protocol", None) != "HTTP" or not isinstance(url, str):
        return False
    link = urlsplit(url)
    if link.scheme not in {"http", "https"} or not link.hostname or link.username is not None or link.password is not None:
        return False
    if link.path.lower().endswith((".m3u", ".m3u8", ".mpd")):
        return False
    validator = None
    # Never use a partially written native download as the starting point.
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        ready = Path(tmp) / "audio"
        with ready.open("wb") as output:
            while not total or output.tell() < total:
                block, total, validator = _read_range(provider, song, output.tell(), total, validator)
                output.write(block)
        ready.replace(path)
    return True


def fetch(request, client_type, root):
    title, artist = request.get("title"), request.get("artist") or ""
    if not _query_text(title) or not _key(title) or not _query_text(artist):
        return _error("invalid_query")
    if "source" in request:
        if request["source"] not in MUSIC_SOURCES:
            return _error("invalid_source")
        sources = (request["source"],)
    else:
        sources = default_music_sources(title)

    search_only = request.get("search_only", False)
    # Browsing lists candidates from every requested source; playback tries one at a time.
    groups = [sources] if search_only else [(source,) for source in sources]
    failure = {"status": "missing"}
    for group in groups:
        (root / DOWNLOAD_MARKER).unlink(missing_ok=True)
        try:
            result = _fetch_sources(title, artist, search_only, client_type, root, group)
        except Exception:
            result = _error("search")
        if result["status"] == "ok":
            return result
        if result["status"] == "error" and failure.get("reason") != "download":
            failure = result
    return failure


def _fetch_sources(title, artist, search_only, client_type, root, sources):
    client = client_type(
        music_sources=list(sources),
        clients_threadings={source: 1 for source in sources},
        init_music_clients_cfg={source: {"work_dir": str(root / source), "max_retries": 1, "search_size_per_source": 1} for source in sources},
    )
    # musicdl reports some HTTP failures through the logger and returns an empty list.
    failures = []

    def mark_failure(*args, **kwargs):
        failures.append(True)

    client.logger_handle.error = mark_failure
    for provider in client.music_clients.values():
        provider.logger_handle.error = mark_failure
    rows = client.search(" ".join(part.strip() for part in (title, artist) if part.strip()))
    # MusicClient does not preserve constructor order. Always prefer the configured source order.
    candidates = [(source, song) for source in sources for song in rows.get(source, []) if song.identifier]
    if search_only:
        if not candidates and failures:
            return _error("search")
        return {"status": "ok", "candidates": [{"source": source, "title": song.song_name, "artist": song.singers} for source, song in candidates]}
    matches = [(source, song) for source, song in candidates if _key(song.song_name or "") == _key(title) and (not artist or _key(song.singers or "") == _key(artist))]
    if not matches:
        return _error("search") if failures else {"status": "missing"}

    # The live server reads this marker without exposing provider logs or signed URLs.
    (root / DOWNLOAD_MARKER).touch()
    for source, song in matches:
        try:
            size_text = str(song.file_size_bytes).strip()
            size = int(size_text) if size_text.isdecimal() else 0
            path = Path(song.save_path).resolve()
            if size > MAX_FILE_BYTES or root not in path.parents or path.exists():
                continue
            try:
                files = client.download([song])
                native_ok = files and Path(files[0].save_path).resolve() == path and path.is_file() and path.stat().st_size >= max(1, size)
            except Exception:
                native_ok = False
            if native_ok or _download_ranges(client.music_clients[source], song, path, size):
                path.replace(root / "audio")
                return {"status": "ok", "source": source, "id": str(song.identifier), "artist": song.singers or "", "path": "audio", "ext": path.suffix.lstrip(".").lower()}
        except Exception:
            continue
    return _error("download")


def main():
    root = Path.cwd().resolve()
    _limit_file_size(MAX_FILE_BYTES)
    # The library creates per-user diagnostic logs during import.
    os.environ["XDG_STATE_HOME"] = str(root)
    os.environ["XDG_CACHE_HOME"] = str(root)
    try:
        from musicdl.musicdl import MusicClient
    except ImportError:
        result = _error("dependency")
    else:
        try:
            request = json.load(sys.stdin)
            result = fetch(request, MusicClient, root)
        except Exception:
            result = _error("search")
    (root / "result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
