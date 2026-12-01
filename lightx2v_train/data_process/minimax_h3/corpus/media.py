"""Timestamp-preserving H3 corpus media preparation, without model inference.

H3's chunked VAE uses F=17*n+5 pixel frames and L=5*n+2 latent frames.
Its /16 spatial VAE and (1,2,2) patches require 32-pixel canvas multiples;
visual token count is L*(height//32)*(width//32). See MiniMax-H3's local
diffusers ``packing.py`` and ``vae/config.json`` (clip_length=17, token_drop=3).
Prepared clips contain exactly 124 original frames on a 24 fps timeline
and the original audio from the same source interval.

``device='cuda:N'`` performs real torch interpolation on that GPU; decoding
and the default x264 encoding run on CPU. H200 has NVDEC but no NVENC. There
is no implicit device/encoder fallback. No torch dependency is needed on CPU.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

FPS = 24
SPATIAL_MULTIPLE = 32
MAX_PIXELS = 1344 * 768
CLIP_FRAMES = 124
CLIP_DURATION = CLIP_FRAMES / FPS
AUDIO_SAMPLE_RATE = 32000
FFMPEG_THREADS = 2


def _run(command: list[str]) -> str:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"{command[0]} failed ({result.returncode}): {result.stderr[-6000:]}")
    return result.stdout


def _number(value, default=0.0):
    try:
        value = float(value)
        return value if math.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def _rate(value) -> float:
    try:
        return float(Fraction(value))
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0


def probe_video(path) -> dict:
    """Read container/stream metadata; frame count is exact when available.

    ffprobe decodes/counts frames only when the container lacks ``nb_frames``.
    Width/height describe displayed orientation, including rotation and SAR.
    Times are seconds relative to the container start, as with ffmpeg ``-ss``.
    """
    path = Path(path).expanduser().resolve()
    payload = json.loads(_run([
        "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path),
    ]))
    streams = payload.get("streams", [])
    videos = [s for s in streams if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")]
    if not videos:
        raise ValueError(f"No video stream in {path}")
    video = videos[0]
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    container = payload.get("format", {})
    origin = _number(container.get("start_time"))
    rotation = _number(video.get("tags", {}).get("rotate"))
    for side in video.get("side_data_list", []):
        if "rotation" in side:
            rotation = _number(side["rotation"])
    coded_width, coded_height = int(video["width"]), int(video["height"])
    sar = _rate(str(video.get("sample_aspect_ratio", "1:1")).replace(":", "/")) or 1.0
    width, height = round(coded_width * sar), coded_height
    decoded_width, decoded_height = coded_width, coded_height
    if round(rotation) % 180:
        width, height = height, width
        decoded_width, decoded_height = coded_height, coded_width
    fps = _rate(video.get("avg_frame_rate")) or _rate(video.get("r_frame_rate"))
    num_frames = int(_number(video.get("nb_frames")))
    if not num_frames:
        counted = json.loads(_run([
            "ffprobe", "-v", "error", "-select_streams", str(video["index"]), "-count_frames",
            "-show_entries", "stream=nb_read_frames", "-of", "json", str(path),
        ]))
        num_frames = int(_number(counted.get("streams", [{}])[0].get("nb_read_frames")))
    video_duration = _number(video.get("duration"), num_frames / fps if fps else 0.0)
    return {
        "path": str(path), "width": width, "height": height,
        "decoded_width": decoded_width, "decoded_height": decoded_height,
        "coded_width": coded_width, "coded_height": coded_height,
        "sample_aspect_ratio": sar, "rotation": rotation,
        "fps": fps, "num_frames": num_frames, "duration": video_duration,
        "video_duration": video_duration, "container_duration": _number(container.get("duration"), video_duration),
        "video_start_time": _number(video.get("start_time")) - origin,
        "video_stream_index": video["index"], "video_codec": video.get("codec_name"),
        "has_audio": audio is not None,
        "audio_stream_index": audio["index"] if audio else None,
        "audio_sample_rate": int(_number(audio.get("sample_rate"))) if audio else None,
        "audio_channels": audio.get("channels") if audio else None,
        "audio_duration": _number(audio.get("duration"), video_duration) if audio else None,
        "audio_start_time": _number(audio.get("start_time")) - origin if audio else None,
    }


def choose_geometry(width, height, max_pixels=MAX_PIXELS) -> tuple[int, int]:
    """Nearest 32-grid canvas to the area-limited source, with minimal crop.

    Large sources are reduced isotropically to the area limit. Small sources
    keep their scale apart from grid rounding. Transcoding cover-resizes and
    center-crops to this canvas, so it never stretches the aspect ratio.
    """
    width, height, max_pixels = float(width), float(height), int(max_pixels)
    if not all(math.isfinite(v) and v > 0 for v in (width, height)) or max_pixels < 32 * 32:
        raise ValueError("Positive source dimensions and max_pixels >= 1024 are required")
    scale = min(1.0, math.sqrt(max_pixels / (width * height)))
    ideal_w, ideal_h = width * scale, height * scale
    candidates = []
    for w_step in range(max(1, math.floor(ideal_w / 32) - 1), max(2, math.ceil(ideal_w / 32) + 2)):
        for h_step in range(max(1, math.floor(ideal_h / 32) - 1), max(2, math.ceil(ideal_h / 32) + 2)):
            w, h = w_step * 32, h_step * 32
            if w * h <= max_pixels:
                distance = ((w - ideal_w) / ideal_w) ** 2 + ((h - ideal_h) / ideal_h) ** 2
                crop = abs(math.log((w / h) / (width / height)))
                candidates.append((distance + crop * crop, crop, -w * h, w, h))
    if not candidates:
        raise ValueError("Source aspect ratio cannot fit the requested area on a 32-pixel grid")
    return min(candidates)[-2:]


class IncompleteClipError(ValueError):
    """The source interval lacks a full clip of real video or audio."""


def _cover_geometry(source: dict, width: int, height: int) -> dict:
    scale = max(width / source["width"], height / source["height"])
    scaled_w = max(width, math.ceil(source["width"] * scale - 1e-8))
    scaled_h = max(height, math.ceil(source["height"] * scale - 1e-8))
    return {"scaled_width": scaled_w, "scaled_height": scaled_h,
            "left": (scaled_w - width) // 2, "top": (scaled_h - height) // 2,
            "width": width, "height": height, "scale": scale}


def _frame_batches(stream, frame_bytes, batch_size):
    """Read packed RGB frames into a reusable buffer, allowing a short final batch."""
    buffer = memoryview(bytearray(frame_bytes * batch_size))
    while True:
        filled = 0
        while filled < len(buffer):
            count = stream.readinto(buffer[filled:])
            if not count:
                break
            filled += count
        if filled % frame_bytes:
            raise RuntimeError("ffmpeg returned an incomplete raw video frame")
        if filled:
            yield buffer[:filled]
        if filled < len(buffer):
            return


def _resize_batch(frames, device, source, crop):
    import torch
    import torch.nn.functional as functional

    with torch.inference_mode():
        tensor = torch.frombuffer(frames, dtype=torch.uint8).reshape(-1, source["decoded_height"], source["decoded_width"], 3)
        tensor = tensor.to(device).permute(0, 3, 1, 2).float()
        tensor = functional.interpolate(tensor, size=(crop["scaled_height"], crop["scaled_width"]),
                                        mode="bilinear", align_corners=False, antialias=True)
        tensor = tensor[:, :, crop["top"]:crop["top"] + crop["height"], crop["left"]:crop["left"] + crop["width"]]
        rgb = tensor.permute(0, 2, 3, 1).round().clamp_(0, 255).to(torch.uint8).contiguous().cpu()
        return memoryview(rgb.numpy()).cast("B")


def transcode_segment(source, destination, *, start, end, width, height, num_frames,
                      fps=FPS, device=None, encoder="cpu", source_metadata=None) -> dict:
    """Cut synchronized streams, resample frames, cover-resize, and encode MP4.

    start/end share the input's timeline. Audio is sample-rate-converted to
    32 kHz stereo. A clip requires a real video frame in each 24 fps interval
    and audio covering the complete window.
    Output is atomically replaced only after its actual geometry is verified.
    """
    source, destination = Path(source).expanduser().resolve(), Path(destination).expanduser().resolve()
    if source == destination:
        raise ValueError("Source and destination must differ")
    start, end = float(start), float(end)
    width, height, num_frames = int(width), int(height), int(num_frames)
    if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
        raise ValueError("Require finite 0 <= start < end")
    if width < 32 or height < 32 or width % 32 or height % 32:
        raise ValueError("H3 width and height must be positive multiples of 32")
    if fps != FPS or num_frames != CLIP_FRAMES:
        raise ValueError(f"Expected {CLIP_FRAMES} frames at {FPS} fps")
    if encoder not in ("cpu", "nvenc"):
        raise ValueError("encoder must be 'cpu' or 'nvenc'")
    device = str(device or "cpu")
    if device != "cpu" and not (device == "cuda" or device.startswith("cuda:")):
        raise ValueError("device must be 'cpu', 'cuda', or 'cuda:N'")
    content_duration, target_duration = end - start, num_frames / fps
    if not math.isclose(content_duration, target_duration, abs_tol=1e-6):
        raise IncompleteClipError(f"Window duration {content_duration} does not contain exactly {num_frames} frames at {fps} fps")
    metadata = source_metadata if source_metadata is not None else probe_video(source)
    if not metadata["has_audio"]:
        raise IncompleteClipError("Source has no audio stream")
    for stream_type in ("video", "audio"):
        stream_start = metadata[f"{stream_type}_start_time"]
        stream_end = stream_start + metadata[f"{stream_type}_duration"]
        if start < stream_start - 1e-6 or end > stream_end + 1e-6:
            raise IncompleteClipError(f"Source {stream_type} covers [{stream_start}, {stream_end}], requested [{start}, {end}]")
    crop = _cover_geometry(metadata, width, height)
    gpu_resize = device.startswith("cuda")
    resize_frames = False
    resize_backend = "ffmpeg_cpu"
    batch_size = 1
    if gpu_resize:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested device {device} is unavailable; select device='cpu' explicitly to use CPU")
        torch.empty(1, device=device)
        decoded = (metadata["decoded_width"], metadata["decoded_height"])
        scaled = (crop["scaled_width"], crop["scaled_height"])
        resize_frames = decoded != scaled or scaled != (width, height)
        resize_backend = "torch_cuda" if resize_frames else "identity"
        # Limit input and output RGB batches to 24 MiB each (one frame at very large resolutions).
        batch_size = max(1, min(8, (24 << 20) // (3 * max(math.prod(decoded), math.prod(scaled)))))
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_dir = tempfile.TemporaryDirectory(prefix=f".{destination.stem}.", dir=destination.parent)
    temporary = Path(temporary_dir.name) / "video.mp4"
    # Keep the first source frame in each 24 fps interval. Unlike ffmpeg's
    # fps filter, select never duplicates a frame to fill a missing interval.
    # Half a millisecond accommodates PTS rounded to Matroska's 1 ms clock.
    slot = f"floor((t+0.0005)*{fps})"
    previous_slot = f"floor((prev_selected_t+0.0005)*{fps})"
    video_filter = (f"trim=end={content_duration:.9f},"
                    f"select='lt({slot},{num_frames})*(isnan(prev_selected_t)+gt({slot},{previous_slot}))'")
    # The rawvideo pipe has no timestamps. Stamp only the real frames selected
    # above on the target grid, so output -t does not round away the last one
    # on fractional-rate inputs (e.g. 30000/1001).
    video_filter += f",settb=1/{fps},setpts=N"
    if not gpu_resize:
        video_filter += (f",scale={crop['scaled_width']}:{crop['scaled_height']}:flags=lanczos,"
                         f"crop={width}:{height}:{crop['left']}:{crop['top']},setsar=1")
    decoder_command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-threads", str(FFMPEG_THREADS),
        "-ss", f"{start:.9f}", "-i", str(source), "-t", f"{content_duration:.9f}",
        "-map", f"0:{metadata['video_stream_index']}", "-an", "-sn", "-dn",
        "-filter_threads", "1", "-vf", video_filter, "-vsync", "0", "-threads", str(FFMPEG_THREADS),
        "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ]
    encoder_command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-threads", str(FFMPEG_THREADS),
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
        "-framerate", str(fps), "-i", "pipe:0",
    ]
    audio_filter = (f"atrim=start=0:end={content_duration:.9f},"
                    f"aresample={AUDIO_SAMPLE_RATE}:async=0,asetpts=N/SR/TB")
    encoder_command += [
        "-threads", str(FFMPEG_THREADS), "-ss", f"{start:.9f}", "-i", str(source),
        "-map", "0:v:0", "-map", f"1:{metadata['audio_stream_index']}", "-af", audio_filter,
        "-c:a", "aac", "-b:a", "192k", "-ar", str(AUDIO_SAMPLE_RATE), "-ac", "2",
    ]
    if encoder == "cpu":
        encoder_command += ["-c:v", "libx264", "-preset", "fast", "-crf", "18"]
    else:
        encoder_command += ["-c:v", "h264_nvenc", "-preset", "medium", "-cq", "18"]
        if device.startswith("cuda:"):
            encoder_command += ["-gpu", device.split(":", 1)[1]]
    encoder_command += ["-pix_fmt", "yuv420p", "-threads", str(FFMPEG_THREADS), "-filter_threads", "1",
                        "-t", f"{target_duration:.9f}", "-movflags", "+faststart", "-map_metadata", "-1", str(temporary)]
    decoder = writer = None
    decoded_frames = 0
    try:
        with tempfile.TemporaryFile() as decoder_log, tempfile.TemporaryFile() as encoder_log:
            decoder = subprocess.Popen(decoder_command, stdout=subprocess.PIPE, stderr=decoder_log)
            writer = subprocess.Popen(encoder_command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=encoder_log)
            frame_bytes = ((metadata["decoded_width"] * metadata["decoded_height"]) if gpu_resize else width * height) * 3
            try:
                for frames in _frame_batches(decoder.stdout, frame_bytes, batch_size):
                    decoded_frames += len(frames) // frame_bytes
                    writer.stdin.write(_resize_batch(frames, device, metadata, crop) if resize_frames else frames)
                writer.stdin.close()
                writer.stdin = None
                decoder.stdout.close()
                decoder.stdout = None
                decoder_status, encoder_status = decoder.wait(), writer.wait()
                if decoder_status or encoder_status:
                    raise RuntimeError(f"Decode/encode failed with statuses {decoder_status}/{encoder_status}")
                if decoded_frames != num_frames:
                    raise IncompleteClipError(f"{decoded_frames} of {num_frames} frame intervals contained an original frame")
            except IncompleteClipError:
                raise
            except Exception as exc:
                for process in (decoder, writer):
                    if process.poll() is None:
                        process.kill()
                    process.wait()
                decoder_log.seek(0)
                encoder_log.seek(0)
                detail = (decoder_log.read() + encoder_log.read()).decode("utf-8", errors="replace")
                raise RuntimeError(f"Media preprocessing failed on device={device}, encoder={encoder}: {exc}\n{detail[-6000:]}") from exc
        measured = probe_video(temporary)
        if (measured["width"], measured["height"], measured["num_frames"]) != (width, height, num_frames):
            raise RuntimeError(f"Output geometry/frame verification failed: {measured}")
        if abs(measured["fps"] - fps) > 1e-6 or abs(measured["duration"] - target_duration) > 1 / fps:
            raise RuntimeError(f"Output timing verification failed: {measured}")
        if not measured["has_audio"] or measured["audio_sample_rate"] != AUDIO_SAMPLE_RATE or measured["audio_channels"] != 2:
            raise RuntimeError("Output audio verification failed")
        # AAC-in-MP4 stream durations may be rounded to a millisecond.
        if abs(measured["audio_duration"] - target_duration) > .0011:
            raise IncompleteClipError(f"Decoded audio covers {measured['audio_duration']} seconds of {target_duration}")
        os.replace(temporary, destination)
    finally:
        for process in (decoder, writer):
            if process is not None:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                for pipe in (process.stdin, process.stdout):
                    if pipe is not None:
                        pipe.close()
        temporary_dir.cleanup()
    measured.update({
        "path": str(destination), "source_path": str(source), "source_start": start, "source_end": end,
        "content_duration": content_duration, "target_duration": target_duration,
        "content_frames": decoded_frames, "padded_frames": 0,
        "padding": {"video_frames": 0, "video_seconds": 0.0, "audio_start_seconds": 0.0, "audio_end_seconds": 0.0},
        "crop": crop, "backend": {"decode": "ffmpeg_cpu", "resize": resize_backend,
                                     "encoder": "libx264" if encoder == "cpu" else "h264_nvenc", "device": device},
        "frame_grid": "17*n+5", "audio_time_stretch": False,
    })
    return measured


def extract_first_frame(video, dest) -> str:
    """Extract the first displayed frame for downstream image captioning."""
    destination = Path(dest).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
          "-threads", str(FFMPEG_THREADS), "-i", str(video), "-map", "0:v:0", "-frames:v", "1",
          "-threads", "1", str(destination)])
    return str(destination)
