# SPDX-License-Identifier: Apache-2.0
"""Media preprocessing for SandAI MAGI-2's ordered reference slots."""

import json
import math
import os
import re
import subprocess
from functools import lru_cache

import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image, ImageOps

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
IMAGE_SIZES = ((1024, 1024), (1200, 896), (896, 1200), (1248, 832), (832, 1248), (1360, 768), (768, 1360), (1440, 720), (720, 1440), (1568, 672), (1776, 592), (592, 1776), (2048, 512), (512, 2048))


@lru_cache(maxsize=128)
def _probe(path, size, modified):
    result = subprocess.run([FFMPEG, "-hide_banner", "-i", path], capture_output=True, text=True, errors="replace")
    return result.stderr


def _report(path):
    stat = os.stat(path)
    return _probe(path, stat.st_size, stat.st_mtime_ns)


def duration(path):
    match = re.search(r"Duration: (\d+):(\d+):([\d.]+),", _report(path))
    if match:
        h, m, s = map(float, match.groups())
        return 3600 * h + 60 * m + s


def parse_groups(value):
    if isinstance(value, str):
        value = json.loads(value) if value.strip() else []
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("reference_groups must be a list")
    groups = []
    clips = {"image_path": [], "audio_path": [], "video_path": []}
    for entry in value:
        if not isinstance(entry, dict):
            raise ValueError("Each reference must be an object")
        paths = {key: entry[key] for key in clips if entry.get(key)}
        if not paths or ("image_path" in paths and len(paths) > 1) or not all(isinstance(path, str) for path in paths.values()):
            raise ValueError("Expected one reference image, audio or video with optional audio")
        video = paths.get("video_path")
        if video and video == paths.get("audio_path") and not re.search(r"^\s*Stream #.*: Audio:", _report(video), re.M):
            del paths["audio_path"]
        kind = "video_path" if video else next(iter(paths))
        clips[kind].append(paths[kind])
        groups.append(paths)

    for kind, paths in clips.items():
        limit = 50 if kind == "image_path" else 10
        if len(paths) > limit:
            raise ValueError(f"At most {limit} references of type {kind}")
        if kind != "image_path":
            lengths = [s for path in paths if (s := duration(path)) is not None]
            if any(s < 1.9 or s > 30.1 for s in lengths) or sum(lengths) > 60 + 0.1 * len(lengths):
                raise ValueError(f"{kind} references must be 2–30 s each and at most 60 s total")
    return groups


def load_image(path):
    if isinstance(path, Image.Image):
        return ImageOps.exif_transpose(path).convert("RGB")
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def first_frame(path, height, width):
    image = load_image(path)
    w, h = image.size
    crop_w, crop_h = min(w, h * width // height), min(h, w * height // width)
    box = ((w - crop_w) / 2, (h - crop_h) / 2, (w + crop_w) / 2, (h + crop_h) / 2)
    image = image.crop(box).resize((width, height), Image.Resampling.LANCZOS)
    pixels = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255)
    return (2 * pixels.permute(2, 0, 1) - 1).bfloat16().float()[None, :, None]


def _pixels(frames):
    return torch.from_numpy(frames).permute(3, 0, 1, 2)[None].float().div_(127.5).sub_(1)


def reference_image(path):
    image = load_image(path)
    ratio = image.width / image.height
    w, h = min(IMAGE_SIZES, key=lambda size: abs(math.log(ratio) - math.log(size[0] / size[1])))
    pad_w = max(0, w - round(h * ratio))
    pad_h = max(0, h - round(w / ratio))

    # Keep the boundary of the black padding on a whole 16-pixel VAE cell.
    def border(pixels):
        return (pixels + 8) // 16 * 16

    x, y = border(pad_w // 2), border(pad_h // 2)
    width, height = w - x - border((pad_w + 1) // 2), h - y - border((pad_h + 1) // 2)
    if min(width, height) < 1:
        x, y = pad_w // 2, pad_h // 2
        width, height = w - pad_w, h - pad_h
    result = Image.new("RGB", (w, h))
    result.paste(image.resize((width, height), Image.Resampling.LANCZOS), (x, y))
    return _pixels(np.array(result)[None])


def video_size(path):
    for stream in re.split(r"^\s*Stream #", _report(path), flags=re.M)[1:]:
        line = stream.splitlines()[0]
        if ": Video:" not in line or "(attached pic)" in line:
            continue
        size = re.search(r"\b(\d{2,5})x(\d{2,5})\b", line.split(": Video:", 1)[1])
        if size:
            w, h = map(int, size.groups())
            sar = re.search(r"\[SAR (\d+):(\d+) DAR", line)
            if sar and min(map(int, sar.groups())) > 0:
                w = round(w * int(sar[1]) / int(sar[2]))
            angle = re.search(r"(?:rotation of |rotate\s*:\s*)(-?[\d.]+)", stream, re.I)
            return (h, w) if angle and round(float(angle[1])) % 180 else (w, h)
    raise ValueError(f"No decodable video stream in {path}")


def _video_grid(w, h):
    area = min(w * h, 896 * 512)
    cells = area // 256
    if not cells:
        raise ValueError("The video must contain at least one 16x16 cell")
    scale = math.sqrt(area / (w * h)) / 16
    x, y = w * scale, h * scale
    if min(x, y) < 1:
        return (16, cells * 16) if x < 1 else (cells * 16, 16)
    pairs = {(i, min(j, cells // i)) for i in (math.floor(x), math.ceil(x)) if i <= cells for j in (math.floor(y), math.ceil(y))}
    pairs.update((min(math.ceil(x), cells // j), j) for j in (math.floor(y), math.ceil(y)) if j <= cells)
    gx, gy = min(pairs, key=lambda p: (abs(math.log((p[0] / p[1]) / (w / h))), -p[0] * p[1]))
    return gx * 16, gy * 16


def _raw_stream(path, *args):
    command = [FFMPEG, "-loglevel", "error", "-threads", "1", "-filter_threads", "1", "-t", "30", "-i", path, *args, "pipe:1"]
    output = subprocess.run(command, stdout=subprocess.PIPE, check=True).stdout
    if not output:
        raise ValueError(f"Empty media stream in {path}")
    return output


def video_frames(path, width, height, fps, max_frames=None):
    limit = ["-frames:v", str(max_frames)] if max_frames else []
    filters = f"fps={fps},scale={width}:{height}:flags=lanczos"
    raw = _raw_stream(path, "-map", "0:V:0", "-an", "-sn", "-vf", filters, *limit, "-pix_fmt", "rgb24", "-f", "rawvideo")
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width, 3).copy()


def reference_video(path):
    frames = video_frames(path, *_video_grid(*video_size(path)), "12.5:start_time=0")
    pad = (1 - len(frames)) % 4
    if pad:
        frames = np.concatenate([frames, frames[-1:].repeat(pad, axis=0)])
    return _pixels(frames)


def load_audio(path, own_track):
    align = ["-af", "aresample=async=1:first_pts=0"] if own_track else []
    raw = _raw_stream(path, "-map", "0:a:0", "-vn", *align, "-ac", "2", "-ar", "44100", "-f", "f32le")
    audio = np.frombuffer(raw, dtype="<f4").reshape(-1, 2).T.copy()
    if not np.isfinite(audio).all():
        raise ValueError(f"Non-finite samples in {path}")
    rms = float(np.sqrt(np.mean(audio**2)))
    if rms > 10 ** (-31 / 20):
        audio *= 10 ** (-31 / 20) / rms
    return torch.from_numpy(audio)
