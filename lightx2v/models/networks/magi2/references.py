# SPDX-License-Identifier: Apache-2.0
"""Reference media parsing, validation, and ffmpeg/PIL preprocessing for official MAGI-2."""

from __future__ import annotations

import functools
import json
import math
import os
import re
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageOps

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
MAX_REFERENCE_SECONDS = 30.0
MAX_REFERENCE_IMAGES, MAX_REFERENCE_VIDEOS, MAX_REFERENCE_AUDIOS = 50, 10, 10
CLIP_SECONDS, TOTAL_SECONDS, SECONDS_SLACK = (2.0, 30.0), 60.0, 0.1
REFERENCE_VIDEO_FPS = 12.5
REFERENCE_VIDEO_PIXELS = 896 * 512
IMAGE_BUCKETS = (
    (1024, 1024),
    (1200, 896),
    (896, 1200),
    (1248, 832),
    (832, 1248),
    (1360, 768),
    (768, 1360),
    (1440, 720),
    (720, 1440),
    (1568, 672),
    (1776, 592),
    (592, 1776),
    (2048, 512),
    (512, 2048),
)
PAD_CELL = 16


def parse_group_paths(value) -> list[dict]:
    """Read and validate the groups before resolving images or probing media."""
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        if os.path.isfile(stripped):
            with open(stripped, encoding="utf-8") as f:
                stripped = f.read().strip()
        value = json.loads(stripped) if stripped else []
    if not isinstance(value, list):
        raise ValueError("reference_groups must be a JSON list")

    groups: list[dict] = []
    for group in value:
        if not isinstance(group, dict):
            raise ValueError("each reference group must be a dict")
        paths = {k: group[k] for k in ("image_path", "video_path", "audio_path") if group.get(k)}
        if not paths or ("image_path" in paths and len(paths) != 1):
            raise ValueError("expected an image_path, a video_path (with optional audio_path), or a standalone audio_path")
        if any(not isinstance(p, str) for p in paths.values()):
            raise ValueError("reference paths must be strings")
        groups.append(paths)
    _check_counts(groups)
    return groups


def parse_groups(value) -> list[dict]:
    """Normalize reference groups and check their media on the inference worker."""
    groups = parse_group_paths(value)
    for paths in groups:
        video = paths.get("video_path")
        if video is not None and paths.get("audio_path") == video and not video_has_audio(video):
            del paths["audio_path"]
    _check_durations(groups)
    return groups


def split_groups(groups: list[dict]) -> tuple[list[str], list[str], list[str], list[int]]:
    """Return `(images, videos, audios, audio_parents)`."""
    images: list[str] = []
    videos: list[str] = []
    audios: list[str] = []
    parents: list[int] = []
    for group in groups:
        if "image_path" in group:
            images.append(group["image_path"])
        elif "video_path" in group:
            videos.append(group["video_path"])
        if "audio_path" in group:
            audios.append(group["audio_path"])
            parents.append(len(videos) - 1 if "video_path" in group else -1)
    return images, videos, audios, parents


def _check_counts(groups: list[dict]) -> None:
    images, videos, audios, parents = split_groups(groups)
    standalone = [a for a, p in zip(audios, parents) if p == -1]
    errors = [
        f"at most {limit} reference {name}, got {len(items)}"
        for name, items, limit in (
            ("images", images, MAX_REFERENCE_IMAGES),
            ("videos", videos, MAX_REFERENCE_VIDEOS),
            ("standalone audios", standalone, MAX_REFERENCE_AUDIOS),
        )
        if len(items) > limit
    ]
    if errors:
        raise ValueError("references exceed limits: " + "; ".join(errors))


def _check_durations(groups: list[dict]) -> None:
    videos = [g["video_path"] for g in groups if "video_path" in g]
    standalone = [g["audio_path"] for g in groups if "audio_path" in g and "video_path" not in g]
    errors = []
    low, high = CLIP_SECONDS
    for name, paths in (("videos", videos), ("standalone audios", standalone)):
        seconds = [s for s in map(media_seconds, paths) if s is not None]
        errors += [f"reference {name} run {low:g}-{high:g} s each, got {s:.2f} s" for s in seconds if not low - SECONDS_SLACK <= s <= high + SECONDS_SLACK]
        if sum(seconds) > TOTAL_SECONDS + SECONDS_SLACK * len(seconds):
            errors.append(f"reference {name} run at most {TOTAL_SECONDS:g} s in all, got {sum(seconds):.2f} s")
    if errors:
        raise ValueError("references exceed limits: " + "; ".join(errors))


_STREAM = re.compile(r"^\s*Stream #")
_SAR = re.compile(r"\[SAR (\d+):(\d+) DAR")
_ROTATION = re.compile(r"display ?matrix: rotation of (-?\d+(?:\.\d+)?)|^\s*rotate\s*: (-?\d+(?:\.\d+)?)", re.I | re.M)
_DURATION = re.compile(r"^  Duration: (\d+):(\d+):(\d+(?:\.\d+)?),", re.M)


@functools.lru_cache(maxsize=256)
def _media_report(path: str, size: int, mtime_ns: int) -> str:
    return subprocess.run([FFMPEG, "-hide_banner", "-i", path], capture_output=True, text=True, errors="replace").stderr


def media_report(path) -> str:
    stat = os.stat(path)
    return _media_report(str(path), stat.st_size, stat.st_mtime_ns)


def media_seconds(path) -> float | None:
    match = _DURATION.search(media_report(path))
    if match is None:
        return None
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def video_has_audio(path) -> bool:
    return any(_STREAM.match(line) and ": Audio:" in line for line in media_report(path).splitlines())


def video_size(path) -> tuple[int, int]:
    lines = media_report(path).splitlines()
    for index, line in enumerate(lines):
        if not _STREAM.match(line) or ": Video:" not in line or "(attached pic)" in line:
            continue
        size = re.search(r"\b(\d{2,5})x(\d{2,5})\b", line.split(": Video:", 1)[1])
        if size is None:
            break
        width, height = int(size[1]), int(size[2])
        if (sar := _SAR.search(line)) and int(sar[1]) > 0 and int(sar[2]) > 0:
            width = round(width * int(sar[1]) / int(sar[2]))
        block = []
        for follow in lines[index + 1 :]:
            if _STREAM.match(follow) or not follow.startswith(" "):
                break
            block.append(follow)
        rotation = 0.0
        for match in _ROTATION.finditer("\n".join(block)):
            rotation = float(match[1] or match[2])
        return (height, width) if round(rotation) % 180 else (width, height)
    raise ValueError(f"cannot find the video size of {path}")


def load_image(path_or_image) -> Image.Image:
    """Load an RGB PIL Image with EXIF orientation applied."""
    if isinstance(path_or_image, Image.Image):
        return ImageOps.exif_transpose(path_or_image).convert("RGB")
    with Image.open(path_or_image) as source:
        source.load()
        return ImageOps.exif_transpose(source).convert("RGB")


def _select_bucket(width: int, height: int) -> tuple[int, int]:
    return min(IMAGE_BUCKETS, key=lambda size: abs(math.log(width / height) - math.log(size[0] / size[1])))


def _contain_size(width: int, height: int, bucket_w: int, bucket_h: int) -> tuple[int, int]:
    if width / height > bucket_w / bucket_h:
        return bucket_w, round(height / width * bucket_w)
    if width / height < bucket_w / bucket_h:
        return round(width / height * bucket_h), bucket_h
    return bucket_w, bucket_h


def _cell_pad(pad: int) -> int:
    return (pad + PAD_CELL // 2) // PAD_CELL * PAD_CELL


def prepare_reference_image(path) -> np.ndarray:
    """`[1, H, W, 3]` uint8 reference image fitted into its nearest aspect bucket on black with 16 px cell pad."""
    image = load_image(path)
    width, height = _select_bucket(*image.size)
    fit_w, fit_h = _contain_size(*image.size, width, height)
    pad_w, pad_h = width - fit_w, height - fit_h
    left, right = _cell_pad(pad_w // 2), _cell_pad(pad_w - pad_w // 2)
    top, bottom = _cell_pad(pad_h // 2), _cell_pad(pad_h - pad_h // 2)
    size = (width - left - right, height - top - bottom)
    if min(size) < 1:
        left, top, size = pad_w // 2, pad_h // 2, (fit_w, fit_h)
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    canvas.paste(image.resize(size, Image.Resampling.LANCZOS), (left, top))
    return np.asarray(canvas).copy()[None]


def area_resize(width: int, height: int, max_pixels: int, multiple: int = 16) -> tuple[int, int]:
    limit = min(width * height, max_pixels)
    cells = limit // (multiple * multiple)
    if cells < 1:
        raise ValueError(f"source area {width * height} cannot fit one {multiple}x{multiple} cell")
    if width % multiple == height % multiple == 0 and width * height <= limit:
        return width, height
    scale = math.sqrt(limit / (width * height))
    ideal_w, ideal_h = width * scale / multiple, height * scale / multiple
    if min(ideal_w, ideal_h) < 1:
        return (multiple, cells * multiple) if ideal_w < ideal_h else (cells * multiple, multiple)
    candidates = set()
    for w in {max(1, math.floor(ideal_w)), max(1, math.ceil(ideal_w))}:
        for h in {max(1, math.floor(ideal_h)), max(1, math.ceil(ideal_h))}:
            if w * h <= cells:
                candidates.add((w, h))
        if w <= cells:
            candidates.add((w, max(1, min(math.ceil(ideal_h), cells // w))))
    for h in {max(1, math.floor(ideal_h)), max(1, math.ceil(ideal_h))}:
        if h <= cells:
            candidates.add((max(1, min(math.ceil(ideal_w), cells // h)), h))
    w, h = min(candidates, key=lambda s: (abs(math.log((s[0] / s[1]) / (width / height))), -s[0] * s[1]))
    return w * multiple, h * multiple


def prepare_reference_video(path) -> np.ndarray:
    """`[T, H, W, 3]` uint8 frames of a reference video at 12.5 fps (up to 30 s), padded to `4k + 1` frames."""
    width, height = area_resize(*video_size(path), REFERENCE_VIDEO_PIXELS)
    command = [
        FFMPEG,
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-t",
        f"{MAX_REFERENCE_SECONDS:g}",
        "-i",
        str(path),
        "-map",
        "0:V:0",
        "-an",
        "-sn",
        "-vf",
        f"fps={REFERENCE_VIDEO_FPS}:start_time=0,scale={width}:{height}:flags=lanczos",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    stdout = subprocess.run(command, capture_output=True, check=True).stdout
    frame_bytes = width * height * 3
    if not stdout or len(stdout) % frame_bytes:
        raise ValueError(f"could not decode complete frames of {path}")
    frames = np.frombuffer(stdout, dtype=np.uint8).reshape(-1, height, width, 3).copy()
    padding = (1 - len(frames)) % 4
    if padding:
        frames = np.concatenate((frames, np.repeat(frames[-1:], padding, axis=0)))
    return frames


def load_reference_audio(path, *, own_track: bool = False) -> np.ndarray:
    """`[2, S]` float32 stereo 44.1 kHz waveform (first 30 s), capped at -31 dB RMS."""
    align = ["-af", "aresample=async=1:first_pts=0"] if own_track else []
    command = [
        FFMPEG,
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-t",
        f"{MAX_REFERENCE_SECONDS:g}",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-vn",
        *align,
        "-ac",
        "2",
        "-ar",
        "44100",
        "-acodec",
        "pcm_f32le",
        "-f",
        "f32le",
        "pipe:1",
    ]
    stdout = subprocess.run(command, capture_output=True, check=True).stdout
    if not stdout or len(stdout) % 8:
        raise ValueError(f"{path} has no decodable audio samples")
    waveform = np.frombuffer(stdout, dtype="<f4").reshape(-1, 2).T.copy()
    if not np.isfinite(waveform).all():
        raise ValueError(f"{path} has nonfinite audio samples")
    rms = float(np.sqrt(np.mean(waveform**2)))
    if rms:
        waveform *= min(1.0, 10 ** (-31 / 20) / rms)
    return waveform
