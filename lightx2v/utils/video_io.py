"""RGB frame processing, single-file video output and FFmpeg encoding."""

import os
import stat
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import imageio_ffmpeg as ffmpeg
import numpy as np
from PIL import Image
from loguru import logger

DEFAULT_X264_OPTIONS = {"preset": "fast", "crf": "25", "thread_type": "frame"}


def resize_rgb_frames(frames: np.ndarray, height: int, width: int, *, workers: int) -> np.ndarray:
    """Lanczos-resize a local batch of uint8 RGB frames in frame order."""
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8 or not frames.size:
        raise ValueError("Expected nonempty uint8 RGB frames [F,H,W,3]")
    if height < 1 or width < 1:
        raise ValueError("Target height and width must be positive")
    if frames.shape[1:3] == (height, width):
        return np.ascontiguousarray(frames)
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")

    resized = np.empty((len(frames), height, width, 3), dtype=np.uint8)

    def resize_one(index):
        resized[index] = np.asarray(Image.fromarray(frames[index]).resize((width, height), Image.Resampling.LANCZOS))

    if workers == 1 or len(frames) == 1:
        for index in range(len(frames)):
            resize_one(index)
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(frames))) as pool:
            # Consume the results to propagate worker exceptions.
            for _ in pool.map(resize_one, range(len(frames))):
                pass
    return resized


def x264_ffmpeg_args() -> list[str]:
    return [arg for name, value in DEFAULT_X264_OPTIONS.items() for arg in (f"-{name}", value)]


def get_videostream_metadata(path: str | Path) -> tuple[float, int, int, int]:
    """Return FPS, frame count, width and height, decoding only if the count is missing."""
    import av

    with av.open(path) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream found in {path}")
        stream = container.streams.video[0]
        fps = float(stream.average_rate or stream.guessed_rate or 0)
        if fps <= 0:
            raise ValueError(f"Missing frame rate for {path}")
        count = stream.frames or sum(1 for _ in container.decode(stream))
        return fps, count, stream.width, stream.height


def resolve_video_output_path(output_path: str | Path) -> Path:
    path = Path(output_path)
    output = path.resolve()
    # Path strips trailing separators and can turn a directory request into a file overwrite.
    if path.name != os.path.basename(output_path) or output.is_dir():
        raise IsADirectoryError(output_path)
    if path.suffix.lower() in {".m3u8", ".mpd"}:
        raise ValueError(f"Expected a single video file, got segmented format {path.suffix}")
    return output


def publish_video(temporary: str | Path, output: str | Path) -> None:
    """Replace the resolved destination without widening its access permissions."""
    if os.path.getsize(temporary) == 0:
        raise RuntimeError(f"Video encoder produced an empty file for {output}")
    if os.path.exists(output):
        mode = os.stat(output).st_mode
        if not stat.S_ISREG(mode):
            raise ValueError(f"Expected a regular video file: {output}")
        os.chmod(temporary, mode & 0o777)
    os.replace(temporary, output)


@contextmanager
def atomic_video_output(output_path: str | Path):
    """Publish a finished video on the same filesystem and discard partial writes."""
    output = resolve_video_output_path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".lightx2v-", dir=output.parent) as directory:
        # The requested filename selects the container even if its symlink target has no suffix.
        temporary = Path(directory) / f"output{Path(output_path).suffix}"
        yield temporary
        publish_video(temporary, output)


def write_muxed_mp4(video_path, audio_path, output_path, *, audio_map, prefer_copy=True, trim_to_shortest=True, timeout=None):
    """Mux into a separate MP4 file, retrying unsupported audio codecs as AAC."""
    # Keep the video and audio sources separate even when FFmpeg selects the default track.
    command = [ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-an", "-i", video_path, "-vn", "-i", audio_path]
    if audio_map is not None:
        command.extend(["-map", "0:v:0", "-map", audio_map])
    command.extend(["-c:v", "copy"])
    if trim_to_shortest:
        command.append("-shortest")
    command.extend(["-movflags", "+faststart", "-f", "mp4"])
    if prefer_copy:
        result = subprocess.run([*command, "-c:a", "copy", output_path], stderr=subprocess.PIPE, timeout=timeout)
        if result.returncode == 0:
            return
    subprocess.run([*command, "-c:a", "aac", "-b:a", "192k", output_path], check=True, stderr=subprocess.PIPE, timeout=timeout)


def resolve_video_pixel_format(width: int, height: int, pixel_format: str = "yuv420p") -> str:
    if pixel_format == "yuv420p" and (width % 2 or height % 2):
        logger.warning("Using yuv444p to preserve the odd video dimensions {}x{}", width, height)
        return "yuv444p"
    return pixel_format


def write_rgb_video(
    frames: np.ndarray,
    output_path: str | Path,
    fps: float,
    *,
    ffmpeg_exe: str,
    lossless: bool = False,
    output_pix_fmt: str = "yuv420p",
    audio_path: str | Path | None = None,
) -> None:
    """Encode uint8 RGB frames in [frames, height, width, channels] order."""
    if len(frames) == 0:
        raise ValueError("Cannot encode a video without frames")
    height, width = frames.shape[1:3]
    raw_input = ["-f", "rawvideo", "-s", f"{width}x{height}", "-pix_fmt", "rgb24", "-r", str(fps), "-threads", "4", "-i", "pipe:0"]
    command = [ffmpeg_exe, "-y", "-loglevel", "error", *raw_input]
    if audio_path is not None:
        command.extend(["-i", audio_path, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k", "-t", str(len(frames) / fps), "-movflags", "+faststart"])

    if lossless:
        codec = ["-c:v", "libx264rgb", "-crf", "0"]
    else:
        output_pix_fmt = resolve_video_pixel_format(width, height, output_pix_fmt)
        # Let FFmpeg select the container's native codec for WebM and WMV.
        codec = [] if Path(output_path).suffix.lower() in {".webm", ".wmv"} else ["-c:v", "libx264", *x264_ffmpeg_args()]
        codec.extend(["-pix_fmt", output_pix_fmt])

    command.extend([*codec, output_path])
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for frame in frames:
            process.stdin.write(np.ascontiguousarray(frame))
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
