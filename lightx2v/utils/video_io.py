"""Video I/O utilities.

1. Video reading and frame processing (metadata, RGB decoding and resizing, VAE output normalization).
2. Output file management (direct writes, atomic writes, and final file replacement).
3. Chunked encoding with PyAV (H.264 video with optional AAC audio).
4. FFmpeg encoding and muxing (RGB frame encoding, audio stream copying and transcoding).
5. Tensor encoding and saving (write_video_tensor encodes frames, while save_video also manages the output file).
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from fractions import Fraction
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING

import imageio_ffmpeg as ffmpeg
import numpy as np
from PIL import Image
from loguru import logger

if TYPE_CHECKING:
    import av
    import torch

    from lightx2v.utils.audio_io import Audio

DEFAULT_X264_OPTIONS = {"preset": "fast", "crf": "25", "thread_type": "frame"}


def get_video_metadata(path: str | Path) -> tuple[float, int, int, int]:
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


def read_rgb_frames(path: str | Path) -> Iterator[np.ndarray]:
    """Yield RGB frames in presentation order."""
    import av

    with av.open(path) as container:
        for frame in container.decode(video=0):
            yield frame.to_ndarray(format="rgb24")


def resize_rgb_frames(frames: np.ndarray, height: int, width: int, *, workers: int) -> np.ndarray:
    """Lanczos-resize a local batch of uint8 RGB frames in frame order."""
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8 or not frames.size:
        raise ValueError("Expected nonempty uint8 RGB frames [F,H,W,3]")
    if height < 1 or width < 1:
        raise ValueError("Target height and width must be positive")
    if frames.shape[1:3] == (height, width):
        return np.ascontiguousarray(frames)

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


def normalize_vae_frames_(vae_output: torch.Tensor) -> torch.Tensor:
    """Map BCHW or BCTHW from [-1, 1] to [0, 1] in place and return NHWC frames."""
    vae_output.add_(1.0).mul_(0.5).clamp_(0.0, 1.0)

    if vae_output.ndim == 5:
        return vae_output.permute(0, 2, 3, 4, 1).flatten(0, 1)
    return vae_output.permute(0, 2, 3, 1)


def resolve_video_output_path(output_path: str | Path) -> Path:
    path = Path(output_path)
    output = path.resolve()
    # Path strips trailing separators and can turn a directory request into a file overwrite.
    if path.name != os.path.basename(output_path) or output.is_dir():
        raise IsADirectoryError(output_path)
    # FFmpeg expands patterns such as frame-%03d.png and can overwrite unrelated files.
    if re.search(r"%[0-9]*d", os.fspath(output_path)):
        raise ValueError(f"Expected a single video file, got an image sequence pattern: {output_path}")
    if path.suffix.lower() in {".m3u8", ".mpd"}:
        raise ValueError(f"Expected a single video file, got segmented format {path.suffix}")
    return output


def _check_nonempty_file(path: str | Path) -> None:
    if os.path.getsize(path) == 0:
        raise RuntimeError(f"Video encoder produced an empty file for {path}")


def publish_video(temporary: str | Path, output: str | Path) -> None:
    """Replace the resolved destination without widening its access permissions."""
    _check_nonempty_file(temporary)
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


@contextmanager
def direct_video_output(output_path: str | Path):
    """Write directly and remove only newly created files on failure."""
    target = resolve_video_output_path(output_path)
    existed = target.exists()
    if existed and not target.is_file():
        raise ValueError(f"Expected a regular video file: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        # The encoder selects the container from the requested name, even for symlinks.
        yield Path(output_path).absolute()
        _check_nonempty_file(target)
    except BaseException:
        if not existed:
            target.unlink(missing_ok=True)
        raise


def add_x264_stream(container: av.container.Container, fps: int | float | Fraction, width: int, height: int, options: Mapping[str, str] | None) -> av.video.VideoStream:
    rate = Fraction(fps).limit_denominator() if isinstance(fps, float) else fps
    return container.add_stream("libx264", rate=rate, width=width, height=height, pix_fmt="yuv420p", options=dict(options or {}))


def get_video_size_and_chunks(video: Iterator[torch.Tensor]) -> tuple[int, int, Iterator[torch.Tensor]]:
    """Read height and width from an FHWC stream without dropping its first chunk."""
    first = next(video, None)
    if first is None:
        raise ValueError("Expected at least one video chunk")
    _, height, width, _ = first.shape
    # An exhausted iterator releases its chunk even while chain keeps streaming.
    return height, width, chain(iter((first,)), video)


def write_video_chunks(container: av.container.Container, stream: av.video.VideoStream, chunks: Iterable[torch.Tensor], audio: Audio | None, *, pixel_format: str = "rgb24") -> None:
    """Mux frame chunks and optional stereo audio, flushing both streams before close."""
    import av

    from lightx2v.utils.audio_io import add_aac_stream, write_stereo_audio

    if audio is not None:
        audio_stream = add_aac_stream(container, audio.sampling_rate)
    for chunk in chunks:
        for pixels in chunk.cpu().numpy():
            frame = av.VideoFrame.from_ndarray(pixels, format=pixel_format)
            container.mux(stream.encode(frame))
    container.mux(stream.encode())
    if audio is not None:
        write_stereo_audio(container, audio_stream, audio)


def encode_video(
    video: torch.Tensor | Iterator[torch.Tensor],
    fps: float,
    audio: Audio | None,
    output_path: str | Path,
    video_chunks_number: int,
    video_codec_options: Mapping[str, str] | None = DEFAULT_X264_OPTIONS,
) -> None:
    """Encode uint8 FHWC RGB chunks and optional stereo AAC to a caller-managed path."""
    import av
    import torch
    from tqdm import tqdm

    if isinstance(video, torch.Tensor):
        video = iter((video,))
    height, width, chunks = get_video_size_and_chunks(video)
    with av.open(output_path, mode="w") as container:
        stream = add_x264_stream(container, fps, width, height, video_codec_options)
        write_video_chunks(container, stream, tqdm(chunks, total=video_chunks_number), audio)


def x264_ffmpeg_args() -> list[str]:
    return [arg for name, value in DEFAULT_X264_OPTIONS.items() for arg in (f"-{name}", value)]


def _audio_output_args(output_path: Path, *, copy: bool = False) -> list[str]:
    suffix = output_path.suffix.lower()
    args = []
    if copy:
        args.extend(["-c:a", "copy"])
    elif suffix not in {".webm", ".wmv"}:
        # Leave WebM and WMV to FFmpeg's native audio encoder.
        args.extend(["-c:a", "aac", "-b:a", "192k"])
    if not suffix:
        args.extend(["-f", "mp4"])
    if suffix in {"", ".mp4", ".m4v", ".mov"}:
        args.extend(["-movflags", "+faststart"])
    return args


def resolve_video_pixel_format(width: int, height: int, pixel_format: str = "yuv420p") -> str:
    if pixel_format == "yuv420p" and (width % 2 or height % 2):
        logger.warning("Using yuv444p to preserve the odd video dimensions {}x{}", width, height)
        return "yuv444p"
    return pixel_format


def mux_video_and_audio(video_path, audio_path, output_path: Path, *, audio_map, prefer_copy=True, trim_to_shortest=True, timeout=None):
    """Copy video into the requested container, retrying incompatible audio with re-encoding."""
    # Keep the video and audio sources separate even when FFmpeg selects the default track.
    command = [ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-an", "-i", video_path, "-vn", "-i", audio_path]
    if audio_map is not None:
        command.extend(["-map", "0:v:0", "-map", audio_map])
    command.extend(["-c:v", "copy"])
    if trim_to_shortest:
        command.append("-shortest")
    if prefer_copy:
        result = subprocess.run([*command, *_audio_output_args(output_path, copy=True), output_path], stderr=subprocess.PIPE, timeout=timeout)
        if result.returncode == 0:
            return
    subprocess.run([*command, *_audio_output_args(output_path), output_path], check=True, stderr=subprocess.PIPE, timeout=timeout)


@contextmanager
def video_output_with_audio(output: Path, audio_path: str | Path | None, *, audio_map: str | None = "1:a?", prefer_copy: bool = True, trim_to_shortest: bool = True):
    """Encode directly or provide a separate video input for FFmpeg to mux into output."""
    if not audio_path or not os.path.isfile(audio_path):
        if audio_path:
            logger.warning("File not found, skip audio mux: {}", audio_path)
        yield output
        return

    # On Windows, FFmpeg cannot reopen a NamedTemporaryFile held by Python.
    with tempfile.TemporaryDirectory(prefix=".lightx2v-", dir=output.parent) as directory:
        video = Path(directory) / f"video{output.suffix}"
        yield video
        _check_nonempty_file(video)
        try:
            mux_video_and_audio(video, audio_path, output, audio_map=audio_map, prefer_copy=prefer_copy, trim_to_shortest=trim_to_shortest)
        except subprocess.CalledProcessError as exc:
            logger.warning("Audio mux failed, keeping the encoded video: {}", exc.stderr.decode(errors="replace"))
            shutil.copyfile(video, output)


def write_rgb_video(
    frames: np.ndarray,
    output_path: Path,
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
        command.extend(["-i", audio_path, "-map", "0:v:0", "-map", "1:a:0", *_audio_output_args(output_path), "-t", str(len(frames) / fps)])

    if lossless:
        codec = ["-c:v", "libx264rgb", "-crf", "0"]
    else:
        output_pix_fmt = resolve_video_pixel_format(width, height, output_pix_fmt)
        # Let FFmpeg select the container's native codec for WebM and WMV.
        codec = [] if output_path.suffix.lower() in {".webm", ".wmv"} else ["-c:v", "libx264", *x264_ffmpeg_args()]
        codec.extend(["-pix_fmt", output_pix_fmt])

    command.extend([*codec, output_path])
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for frame in frames:
            process.stdin.write(np.ascontiguousarray(frame))
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)


def write_video_tensor(images: torch.Tensor, output: Path, fps: float, method: str) -> None:
    """Encode NHWC RGB frames (uint8 or floats in [0, 1]) to a path managed by the caller."""
    import torch

    assert images.ndim == 4 and images.shape[-1] == 3, "Input must be [N, H, W, C] with C=3"
    if method not in ("imageio", "ffmpeg"):
        raise ValueError(f"Unknown save method: {method}")

    pixels = images if images.dtype == torch.uint8 else (images * 255).clamp_(0, 255).to(torch.uint8)
    frames = pixels.cpu().numpy()
    # Pillow also registers read-only video formats such as MPEG.
    if method == "imageio" and Image.registered_extensions().get(output.suffix.lower()) in Image.SAVE:
        import imageio

        imageio.mimsave(output, frames, duration=round(1000 / fps))
    else:
        write_rgb_video(frames, output, fps, ffmpeg_exe=ffmpeg.get_ffmpeg_exe())


def save_video(
    images: torch.Tensor,
    output_path: str | Path,
    fps: float,
    method: str = "imageio",
    *,
    audio_path: str | Path | None = None,
    audio_map: str | None = "1:a?",
    prefer_copy: bool = True,
) -> None:
    """Save a complete batch of NHWC frames, optionally adding audio from a second source."""
    with direct_video_output(output_path) as output, video_output_with_audio(output, audio_path, audio_map=audio_map, prefer_copy=prefer_copy) as video:
        write_video_tensor(images, video, fps, method)
