"""Shared H.264 output settings and FFmpeg RGB frame writer."""

import subprocess
from pathlib import Path

import numpy as np
from loguru import logger

DEFAULT_X264_OPTIONS = {"preset": "fast", "crf": "25", "thread_type": "frame"}


def x264_ffmpeg_args() -> list[str]:
    return [arg for name, value in DEFAULT_X264_OPTIONS.items() for arg in (f"-{name}", value)]


def write_rgb_video(frames: np.ndarray, output_path: str, fps: float, *, ffmpeg_exe: str, lossless: bool = False, output_pix_fmt: str = "yuv420p", audio_path: str | None = None) -> None:
    """Encode uint8 RGB frames in [frames, height, width, channels] order."""
    height, width = frames.shape[1:3]
    if lossless:
        codec = ["-c:v", "libx264rgb", "-crf", "0"]
    else:
        if output_pix_fmt == "yuv420p" and (width % 2 or height % 2):
            logger.warning("Using yuv444p to preserve the odd video dimensions {}x{}", width, height)
            output_pix_fmt = "yuv444p"
        codec = ["-c:v", "libx264", *x264_ffmpeg_args(), "-pix_fmt", output_pix_fmt]

    raw_input = ["-f", "rawvideo", "-s", f"{width}x{height}", "-pix_fmt", "rgb24", "-r", str(fps), "-threads", "4", "-i", "pipe:0"]
    command = [ffmpeg_exe, "-y", "-loglevel", "error", *raw_input]
    if audio_path is not None:
        command.extend(["-i", str(audio_path), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k", "-t", str(len(frames) / fps)])
    if audio_path is not None or Path(output_path).suffix.lower() == ".mp4":
        command.extend(["-movflags", "+faststart"])
    command.extend([*codec, output_path])
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for frame in frames:
            process.stdin.write(np.ascontiguousarray(frame))
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
