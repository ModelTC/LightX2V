"""Bilibili RefA2V song lookup, voice conversion, caching and PCM playback."""

import asyncio
import fcntl
import hashlib
import json
import math
import os
import signal
import tempfile
import time
import unicodedata
import wave
from contextlib import asynccontextmanager, contextmanager, suppress
from pathlib import Path
from typing import AsyncIterator

import aiohttp
from loguru import logger

from .config import require_musicdl_python
from .logging_utils import log_preview
from .musicdl_worker import DOWNLOAD_MARKER, MUSIC_SOURCES

_MUSICDL_WORKER = Path(__file__).with_name("musicdl_worker.py").resolve()
_MUSICDL_TIMEOUT = 20  # Per source, including search and download.
_MUSICDL_LOG_INTERVAL = 10
_AUDIO_FORMATS = {
    "wav": ".wav",
    "mp3": ".mp3",
    "flac": ".flac",
    "mov": ".m4a",
    "ogg": ".ogg",
    "aac": ".aac",
    "matroska": ".mka",
}
_AUDIO_SUFFIXES = set(_AUDIO_FORMATS.values()) | {".opus", ".mp4", ".webm"}
_REFERENCE_SECONDS = 15
_REFERENCE_TEXT = (
    "晚上好，欢迎来到我的直播间。今天想和大家分享一首喜欢的歌。"
    "窗外的天空慢慢暗了下来，街角的灯也亮起来了。"
    "我喜欢这样安静又热闹的时刻，能听见你们的声音，也能把我的心情唱给你们听。"
    "接下来请放松一点，让我们一起跟着旋律，慢慢走进这首歌。"
)


class SongUnavailable(Exception):
    """A song request failed with a message suitable for the live host."""


class SongService:
    def __init__(self, config, tts, tasks):
        self.config = config
        self.tts = tts
        self.tasks = tasks
        self.root = Path(config.song_dir).expanduser() if config.song_dir else None
        self.enabled = self.root is not None
        self.needs_reference = self.enabled and tasks.m2m_enabled

    async def prewarm(self) -> Path | None:
        """Generate the selected host voice without enqueuing any live PCM."""
        if not self.needs_reference:
            return None
        config = self.config
        rate = config.tts_sample_rate
        voice = _key("volc-tts-reference-v1", config.tts_url, config.tts_voice, config.tts_resource_id, rate, _REFERENCE_TEXT)
        path = self.root / "voices" / (voice + ".wav")
        async with _cache_lock(path):
            if await asyncio.to_thread(_valid_reference, path, rate):
                return path

            async def text():
                yield _REFERENCE_TEXT

            start = time.monotonic()
            pcm = bytearray()
            limit = _REFERENCE_SECONDS * rate * 2
            stream = self.tts.synthesize(text())
            try:
                async for data in stream:
                    if data and len(pcm) < limit:
                        pcm.extend(data[: limit - len(pcm)])
            finally:
                await stream.aclose()
            with _atomic_output(path) as tmp:
                with wave.open(str(tmp), "wb") as f:
                    f.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                    f.writeframes(pcm)
                if not _valid_reference(tmp, rate):
                    raise SongUnavailable("还没准备好我的演唱音色，稍后再点一次吧。")
            logger.info("[Bili] 点歌参考音色已缓存 | seconds={:.2f} elapsed={:.2f}s", len(pcm) / (rate * 2), time.monotonic() - start)
        return path

    async def prepare_with_artist(self, title: str, artist: str | None = None) -> tuple[Path, str]:
        """Return the playable cover and the matched original artist for announcements."""
        if artist is None:
            artist = ""
        if not isinstance(title, str) or not title.strip() or not isinstance(artist, str):
            raise SongUnavailable("请告诉我想听的歌名。")
        title, artist = title.strip(), artist.strip()
        if not self.enabled:
            raise SongUnavailable("目前还不能点歌。")
        song = log_preview({"title": title, "artist": artist}, self.config)
        voice = _cache_name(self.config.tts_voice)
        logger.debug("[Bili][点歌] 开始准备歌曲 | song={} | voice={}", song, log_preview(voice, self.config))
        covers = self.root / "covers" / voice
        originals = self.root / "originals"
        cached = await _find_cover(covers, title, artist)
        if cached is not None:
            return cached
        # An original's alias identifies the same cover even after the source audio is removed.
        aliases = await asyncio.to_thread(_alias_targets, originals, title, artist)
        for singer, name in sorted(aliases):
            cached = await _find_cover(covers, name, singer)
            if cached is not None:
                return cached
        logger.debug("[Bili][点歌] cover 缓存未命中 | song={}", song)
        original = None
        duration = None
        for path, singer in await asyncio.to_thread(_local_candidates, originals, title, artist, aliases):
            try:
                duration = await probe_audio(path)
            except (SongUnavailable, OSError) as error:
                logger.debug("[Bili][点歌] 本地原曲不可用 | file={!r} | error={}", path.name, error)
                continue
            original = path, singer
            break
        if original:
            logger.debug("[Bili][点歌] 本地原曲命中 | file={}", log_preview(original[0].name, self.config))
        else:
            logger.debug("[Bili][点歌] 本地原曲未命中 | song={}", song)
        uploader_only = False
        requested_title = title
        if original is None and self.needs_reference:
            if len(aliases) == 1:
                artist, title = next(iter(aliases))
            try:
                original = await fetch_original(title, artist, self.root / "downloads")
            except Exception as error:
                logger.warning("[Bili][点歌] 获取原曲失败 | song={} | error={!r}", song, error)
            if original is not None:
                # BilibiliMusicClient identifies the uploader, who can differ from the original artist.
                uploader_only = _track_metadata(original[0]).get("source") == "BilibiliMusicClient"
        if original is None:
            raise SongUnavailable(f"很抱歉，我没有找到《{requested_title}》的原曲，换一首其他的歌吧。")
        if not self.needs_reference:
            raise SongUnavailable("这首歌还没有准备好演唱版本。")
        path, singer = original
        original_artist = "" if uploader_only else singer
        if path.parent == originals:
            title = path.stem.partition(" - ")[2] or path.stem
        stem = _track_stem(f"{title}（上传：{singer}）") if uploader_only and singer else _track_stem(title, original_artist)
        # Serialize requests for the same title, including variants differing only by case.
        lock = covers / ".metadata" / _key(normalize_name(title))
        async with _cache_lock(lock):
            cached = await _find_cover(covers, title, singer)
            if cached is not None:
                return cached[0], cached[1] if not uploader_only else artist
            if duration is None:
                duration = await probe_audio(path)
            reference = await self.prewarm()
            with tempfile.TemporaryDirectory(prefix=".convert-", dir=covers) as work:
                tmp = Path(work) / "audio"
                try:
                    await self.tasks.convert_song(path, reference, tmp)
                except asyncio.TimeoutError:
                    raise SongUnavailable("这首歌换声等了太久，稍后再试吧。") from None
                except (aiohttp.ClientError, OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
                    logger.warning("[Bili] 整曲换声失败 | error={}", type(error).__name__)
                    raise SongUnavailable("这首歌这次没能换好声音，稍后再试吧。") from None
                suffix = await _check_cover_duration(tmp, duration)
                product = covers / (stem + suffix)
                if product.is_file():
                    previous = _track_metadata(product)
                    if previous and _song_identity(previous) != (normalize_name(title), normalize_name(singer)):
                        product = covers / (stem + " [" + _key(title, singer)[:10] + "]" + suffix)
                _publish_audio(tmp, product, dict(title=title, singer=singer, artist=original_artist, duration=duration))
            logger.info("[Bili] 演唱成品已缓存 | file={} seconds={:.2f}", product.name, duration)
        return product, original_artist or artist


async def decode_song(path: Path, sample_rate: int, chunk_bytes: int) -> AsyncIterator[bytes]:
    process = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-protocol_whitelist",
        "file,pipe",
        "-format_whitelist",
        "wav,mp3,flac,mov,ogg,aac,matroska",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "s16le",
        "pipe:1",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        limit=chunk_bytes,
    )
    try:
        # Pre-read two model chunks before opening the live audio segment.
        size = 2 * chunk_bytes
        while True:
            try:
                pcm = await process.stdout.readexactly(size)
            except asyncio.IncompleteReadError as end:
                if await process.wait() != 0:
                    raise ValueError("Song audio decoding failed")
                if end.partial:
                    yield end.partial
                return
            yield pcm
            size = chunk_bytes
    finally:
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        # FFmpeg may have exited while its stdout transport is still paused.
        # Finish draining even if the reader's interrupt arrives during cleanup.
        drain = asyncio.create_task(process.communicate())
        try:
            await asyncio.shield(drain)
        except asyncio.CancelledError:
            await drain
            raise


@asynccontextmanager
async def _cache_lock(path):
    lock_path = path.with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        with lock_path.open("a+b") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                # The previous owner can unlink this inode between open() and flock().
                acquired = os.path.samestat(os.fstat(lock.fileno()), lock_path.stat())
            except (BlockingIOError, FileNotFoundError):
                acquired = False
            if acquired:
                try:
                    yield
                finally:
                    lock_path.unlink(missing_ok=True)
                return
        await asyncio.sleep(0.1)


@contextmanager
def _atomic_output(path):
    fd, name = tempfile.mkstemp(prefix="." + path.stem + "-", suffix=path.suffix, dir=path.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        yield tmp
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


async def probe_audio(path: Path) -> float:
    return (await probe_audio_file(path))[0]


async def probe_audio_file(path: Path) -> tuple[float, str]:
    duration, suffix, _ = await _probe_audio_details(path)
    return duration, suffix


async def _probe_audio_details(path: Path) -> tuple[float, str, str]:
    """Read duration, container extension and codec from the first audio stream."""
    proc = await asyncio.create_subprocess_exec(
        "ffprobe",
        "-v",
        "error",
        "-protocol_whitelist",
        "file,pipe",
        "-format_whitelist",
        "wav,mp3,flac,mov,ogg,aac,matroska",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_type,codec_name:format=duration,format_name",
        "-of",
        "json",
        str(path.resolve()),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        output, _ = await proc.communicate()
    except asyncio.CancelledError:
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        await proc.communicate()
        raise
    try:
        info = json.loads(output)
        duration = float(info["format"]["duration"])
        if not proc.returncode and info["streams"][0]["codec_type"] == "audio" and math.isfinite(duration) and duration > 0:
            for name in info["format"]["format_name"].split(","):
                if name in _AUDIO_FORMATS:
                    return duration, _AUDIO_FORMATS[name], info["streams"][0]["codec_name"]
    except (ValueError, TypeError, KeyError, IndexError):
        pass
    raise SongUnavailable("这份歌曲音频暂时无法播放。")


async def cache_mp3(source: Path, destination: Path) -> float:
    """Stage a musicdl original as MP3 in its work directory and return its duration."""
    duration, suffix, codec = await _probe_audio_details(source)
    if suffix == ".mp3" and codec == "mp3":
        destination.hardlink_to(source)
        return duration

    with _atomic_output(destination) as tmp:
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-protocol_whitelist",
            "file,pipe",
            "-format_whitelist",
            "wav,mp3,flac,mov,ogg,aac,matroska",
            "-i",
            str(source),
            "-map",
            "0:a:0",
            "-c:a",
            "libmp3lame",
            "-q:a",
            "2",
            "-f",
            "mp3",
            str(tmp),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            status = await proc.wait()
        except asyncio.CancelledError:
            with suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()
            raise
        if status:
            raise SongUnavailable("这首歌暂时无法转成 MP3。")
        seconds, mp3_suffix, mp3_codec = await _probe_audio_details(tmp)
        # Raw AAC duration is a bitrate estimate. Other containers allow a small MP3 padding margin.
        tolerance = max(0.25, duration * 0.02) if suffix == ".aac" else 0.25
        if mp3_suffix != ".mp3" or mp3_codec != "mp3" or abs(seconds - duration) > tolerance:
            raise SongUnavailable("这次下载的歌曲转成 MP3 后校验失败。")
    return seconds


def normalize_name(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _song_key(stem: str) -> tuple[str, str]:
    artist, sep, title = stem.partition(" - ")
    return (normalize_name(artist), normalize_name(title)) if sep else ("", normalize_name(stem))


def _alias_targets(directory, title, artist):
    alias_file = directory / "aliases.json"
    if not alias_file.is_file():
        return set()
    title, artist = normalize_name(title), normalize_name(artist)
    aliases = json.loads(alias_file.read_text(encoding="utf-8"))
    targets = {_song_key(stem) for alias, stem in aliases.items() if normalize_name(alias) == title}
    return {key for key in targets if not artist or key[0] == artist}


def _local_candidates(directory, title, artist, aliases):
    """Prefer the first playable local file in stable filename order."""
    title, artist = normalize_name(title), normalize_name(artist)
    matches = []
    for path in sorted(directory.glob("*")):
        if path.suffix.lower() not in _AUDIO_SUFFIXES or path.name.startswith(".") or not path.is_file():
            continue
        singer, name = key = _song_key(path.stem)
        if (name == title or key in aliases) and (not artist or artist == singer):
            matches.append((path, path.stem.partition(" - ")[0].strip() if singer else ""))
    return matches


def _cache_name(value):
    # Ordinary voice IDs and song names stay readable. Reserve ~ for escaped components.
    if value and not value.startswith((".", "~")) and value.isprintable() and "/" not in value and "\\" not in value and len(value.encode()) <= 180:
        return value
    return "~" + _key(value)


def _track_stem(title: str, artist: str = "") -> str:
    """Preserve display spelling, reserving path separators and space for suffixes."""
    name = f"{artist} - {title}" if artist else title
    safe = "".join(c if c.isprintable() and c not in "/\\" else "_" for c in name).strip().lstrip(".")
    ambiguous = " - " in artist or (not artist and " - " in title)
    if not safe or safe != name or ambiguous or len(safe.encode()) > 180:
        safe = safe.encode()[:160].decode(errors="ignore").strip() + " [" + _key(title, artist)[:10] + "]"
    return safe


def _publish_audio(audio: Path, path: Path, record: dict) -> None:
    metadata = path.parent / ".metadata" / (path.name + ".json")
    metadata.parent.mkdir(exist_ok=True)
    audio.chmod(0o644)
    with _atomic_output(metadata) as tmp:
        tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    try:
        audio.replace(path)
    except OSError:
        if not path.exists():
            metadata.unlink(missing_ok=True)
        raise


def _track_metadata(path: Path) -> dict:
    metadata = path.parent / ".metadata" / (path.name + ".json")
    try:
        record = json.loads(metadata.read_text(encoding="utf-8"))
        return record if isinstance(record, dict) else {}
    except (OSError, ValueError):
        return {}


def _song_identity(record):
    return normalize_name(record.get("title", "")), normalize_name(record.get("singer", ""))


async def _find_cover(directory, title, artist):
    title_key, artist_key = normalize_name(title), normalize_name(artist)
    targets = _alias_targets(directory, title, artist)
    for path in sorted(directory.glob("*")):
        if path.name.startswith(".") or path.suffix.lower() not in _AUDIO_SUFFIXES or not path.is_file():
            continue
        record = _track_metadata(path)
        # Managed covers carry the original spelling, source duration and uploader identity.
        if record:
            if not all(isinstance(record.get(k), str) for k in ("title", "singer", "artist")):
                continue
            name, singer = _song_identity(record)
            display_artist = record["artist"] or artist
        else:
            if (path.parent / ".metadata" / (path.name + ".json")).exists():
                continue
            singer, name = _song_key(path.stem)
            display_artist = path.stem.partition(" - ")[0] if singer else ""
        if (name != title_key and (singer, name) not in targets) or (artist_key and singer != artist_key):
            continue
        try:
            if record:
                expected = record.get("duration")
                if not isinstance(expected, (int, float)) or not math.isfinite(expected) or expected <= 0:
                    continue
                await _check_cover_duration(path, expected)
            else:
                await probe_audio(path)
        except SongUnavailable:
            continue
        logger.debug("[Bili][点歌] cover 缓存命中 | voice={!r} | file={!r}", directory.name, path.name)
        return path, display_artist
    return None


def _key(*values):
    return hashlib.sha256(json.dumps(values, ensure_ascii=False).encode()).hexdigest()


def _valid_reference(path: Path, rate: int) -> bool:
    try:
        with wave.open(str(path), "rb") as audio:
            frames = audio.getnframes()
            if audio.getnchannels() != 1 or audio.getsampwidth() != 2 or audio.getframerate() != rate or not 12 * rate <= frames <= _REFERENCE_SECONDS * rate:
                return False
            pcm = audio.readframes(frames)
            return len(pcm) == frames * 2 and any(pcm)
    except (OSError, EOFError, wave.Error):
        return False


async def _check_cover_duration(path: Path, source_seconds: float) -> str:
    seconds, suffix = await probe_audio_file(path)
    if abs(seconds - source_seconds) > max(1.0, 0.02 * source_seconds):
        logger.warning("[Bili] 换声成品时长与原曲不同 | source={:.2f}s result={:.2f}s", source_seconds, seconds)
        raise SongUnavailable("这次拿到的演唱版本时长不对，暂时唱不了这首。")
    return suffix


def _download_key(*parts):
    # The download query index hashes ASCII-escaped JSON, including Chinese titles.
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


async def _run_musicdl_source(directory, title, artist, source):
    keep = {"PATH", "LANG", "LANGUAGE", "TZ", "LD_LIBRARY_PATH", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "SSL_CERT_FILE", "SSL_CERT_DIR"}
    env = {k: v for k, v in os.environ.items() if k.upper() in keep or k.startswith("LC_")}
    env.update(HOME=str(directory), TMPDIR=str(directory))
    try:
        proc = await asyncio.create_subprocess_exec(
            require_musicdl_python(),
            _MUSICDL_WORKER,
            cwd=directory,
            env=env,
            start_new_session=True,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except (OSError, ValueError):
        raise SongUnavailable("musicdl 的运行环境还没准备好。") from None
    request = json.dumps({"title": title, "artist": artist, "source": source}).encode()
    try:
        await asyncio.wait_for(proc.communicate(request), _MUSICDL_TIMEOUT)
    except (asyncio.TimeoutError, asyncio.CancelledError) as error:
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        await proc.wait()
        if isinstance(error, asyncio.CancelledError):
            raise
        return {"status": "error", "reason": "timeout"}

    record = directory / "result.json"
    if proc.returncode or record.is_symlink() or not record.is_file() or record.stat().st_size > 64 * 1024:
        return {"status": "error", "reason": "worker"}
    try:
        result = json.loads(record.read_text(encoding="utf-8"))
        if result["status"] == "ok":
            singer = result["artist"]
            if not isinstance(singer, str) or (artist and normalize_name(singer) != normalize_name(artist)):
                raise ValueError("Unexpected artist")
            if result["source"] != source or not isinstance(result["id"], str) or not result["id"]:
                raise ValueError("Unexpected musicdl track")
        return result
    except (ValueError, OSError, KeyError, TypeError):
        return {"status": "error", "reason": "invalid_result"}


async def _run_musicdl(directory, title, artist, source=None):
    if source is not None and source not in MUSIC_SOURCES:
        raise SongUnavailable("不支持的曲源。")
    failure = None
    for current in (source,) if source else MUSIC_SOURCES:
        started = time.monotonic()
        logger.info("[Bili][点歌] musicdl 尝试曲源 | source={} | timeout={}s", current, _MUSICDL_TIMEOUT)
        # A timed-out worker may leave partial audio and a download marker behind.
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            work = Path(temp)
            result = await _run_musicdl_source(work, title, artist, current)
            if result["status"] == "ok":
                audio = work / "audio"
                if not audio.is_symlink() and audio.is_file() and 0 < audio.stat().st_size <= 512 * 1024 * 1024:
                    audio.replace(directory / "audio")
                    return current, result["id"], result["artist"].strip()
                result = {"status": "error", "reason": "invalid_result"}
        reason = result.get("reason", result["status"])
        logger.info("[Bili][点歌] musicdl 曲源未命中 | source={} | reason={} | elapsed={:.1f}s", current, reason, time.monotonic() - started)
        if reason in ("dependency", "invalid_query"):
            failure = reason
            break
        if reason != "missing" and failure != "download":
            failure = reason
    if failure is None:
        return None
    errors = {
        "timeout": "曲库搜索或下载超时了，稍后再试吧。",
        "worker": "曲库下载程序暂时无法返回结果。",
        "invalid_result": "曲库下载程序返回的数据无效。",
        "search": "曲库搜索暂时没有成功，稍后再试吧。",
        "download": "找到了这首歌，但这次没能下载下来。",
        "invalid_query": "请检查歌名后再试试。",
        "dependency": "musicdl 的运行环境还没准备好。",
    }
    raise SongUnavailable(errors.get(failure, "曲库暂时无法获取这首歌。"))


def _indexed_original(downloads, query, title_key, artist_key):
    if query.is_symlink() or not query.is_file() or query.stat().st_size > 255:
        return None
    try:
        name = query.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None
    track = downloads / name
    if name != Path(name).name or track.suffix != ".mp3" or track.is_symlink() or not track.is_file():
        return None
    record = _track_metadata(track)
    title, singer = record.get("title"), record.get("singer")
    if not isinstance(title, str) or not isinstance(singer, str):
        return None
    if normalize_name(title) == title_key and (not artist_key or normalize_name(singer) == artist_key):
        return track, singer


async def fetch_original(title: str, artist: str, downloads: Path) -> tuple[Path, str] | None:
    """Cache a musicdl download as a named MP3, with lookup data out of sight."""
    metadata = downloads / ".metadata"
    title_key, artist_key = normalize_name(title), normalize_name(artist or "")
    query = metadata / "queries" / _download_key(title_key, artist_key)
    async with _cache_lock(metadata / _download_key(title_key)):
        cached = _indexed_original(downloads, query, title_key, artist_key)
        if cached is not None:
            with suppress(SongUnavailable):
                _, suffix, codec = await _probe_audio_details(cached[0])
                if suffix == ".mp3" and codec == "mp3":
                    logger.debug("[Bili][点歌] musicdl 原曲缓存命中 | file={!r}", cached[0].name)
                    return cached

        logger.debug("[Bili][点歌] musicdl 原曲缓存未命中 | title={!r} | artist={!r}", title, artist)
        with tempfile.TemporaryDirectory(prefix=".download-", dir=downloads) as temp:
            directory = Path(temp)
            loop = asyncio.get_running_loop()
            started = loop.time()

            def log_progress():
                nonlocal reminder
                stage = "下载" if any(directory.glob(f"*/{DOWNLOAD_MARKER}")) else "搜索"
                logger.info("[Bili][点歌] musicdl {}中 | title={!r} | elapsed={:.1f}s", stage, title, loop.time() - started)
                reminder = loop.call_later(_MUSICDL_LOG_INTERVAL, log_progress)

            logger.info("[Bili][点歌] musicdl 开始搜索原曲 | title={!r} | artist={!r}", title, artist)
            reminder = loop.call_later(_MUSICDL_LOG_INTERVAL, log_progress)
            try:
                result = await _run_musicdl(directory, title, artist)
            except asyncio.CancelledError:
                logger.info("[Bili][点歌] musicdl 已取消 | title={!r} | elapsed={:.1f}s", title, loop.time() - started)
                raise
            finally:
                reminder.cancel()
            if result is None:
                logger.info("[Bili][点歌] musicdl 未找到匹配歌曲 | title={!r} | elapsed={:.1f}s", title, loop.time() - started)
                return None
            source, track_id, singer = result
            audio = directory / "audio"
            logger.info("[Bili][点歌] musicdl 原曲下载完成 | title={!r} | source={} | bytes={} | elapsed={:.1f}s", title, source, audio.stat().st_size, loop.time() - started)
            mp3 = directory / "original.mp3"
            await cache_mp3(audio, mp3)
            original_artist = "" if source == "BilibiliMusicClient" else singer
            label = f"{title}（上传：{singer}）" if singer and not original_artist else title
            track = downloads / (_track_stem(label, original_artist) + ".mp3")
            info = {"title": title, "artist": original_artist, "singer": singer, "source": source, "id": track_id}
            _publish_audio(mp3, track, info)
            query.parent.mkdir(exist_ok=True)
            queries = [query]
            if singer and not artist:
                queries.append(query.with_name(_download_key(title_key, normalize_name(singer))))
            for index in queries:
                with _atomic_output(index) as tmp:
                    tmp.write_text(track.name, encoding="utf-8")
            logger.info("[Bili] musicdl 原曲已缓存 | source={} file={}", source, track.name)
            return track, singer
