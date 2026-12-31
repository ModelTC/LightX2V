"""Bounded, incremental local video output for autoregressive requests."""

import math
import os
import queue
import subprocess
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path

import torch

from lightx2v.utils.video_io import publish_video, resolve_video_output_path


class StreamingVideoWriter:
    """Encode CPU RGB chunks while inference produces the next chunk."""

    def __init__(self, path, fps):
        self.path = resolve_video_output_path(os.path.expanduser(path))
        if self.path.suffix.lower() != ".mp4":
            raise ValueError("Autoregressive streaming video output requires an .mp4 path")
        if fps <= 0:
            raise ValueError("Streaming output requires positive FPS")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._directory = tempfile.TemporaryDirectory(prefix=".lightx2v-", dir=self.path.parent)
        self.temporary_path = Path(self._directory.name) / "video.mp4"
        self.fps = fps
        self.frames = 0
        self._frame_size = None
        self._queue = queue.Queue(maxsize=2)
        self._thread = None
        self._process = None
        self._error = None
        self._closed = False
        self._audio = None
        self._expected_frames = None

    def _raise_error(self):
        if self._error is not None:
            raise RuntimeError("Streaming video encoding failed") from self._error

    def _put(self, item):
        while True:
            self._raise_error()
            try:
                self._queue.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def start(self, height, width):
        """Start the encoder for frames of the given height and width."""
        if self._closed:
            raise RuntimeError("Streaming video writer is closed")
        frame_size = (height, width)
        if self._frame_size == frame_size:
            return
        if self._frame_size is not None:
            raise ValueError("Video geometry changed during streaming output")
        if height % 2 or width % 2:
            raise ValueError("H.264 yuv420p output requires even height and width")
        self._frame_size = frame_size
        self._thread = threading.Thread(target=self._encode, name="ar-video-writer", daemon=True)
        self._thread.start()

    def submit(self, frames):
        """Queue an owned copy of a uint8 [frames,height,width,RGB] CPU chunk."""
        if frames.device.type != "cpu" or frames.dtype != torch.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
            raise ValueError("Streaming video frames must be CPU uint8 [F,H,W,3]")
        if not frames.shape[0]:
            return
        self.start(*frames.shape[1:3])
        self._put(frames.clone(memory_format=torch.contiguous_format))
        self.frames += frames.shape[0]

    def _video_options(self):
        height, width = self._frame_size
        video_input = [
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            str(self.fps),
            "-i",
            "pipe:0",
        ]
        # PyAV's AVRational has no __round__. Keep the exact input rate above.
        gop = str(max(1, round(float(self.fps))))
        video_codec = [
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-tune",
            "zerolatency",
            "-g",
            gop,
            "-keyint_min",
            gop,
            "-sc_threshold",
            "0",
            "-crf",
            "18",
            "-threads",
            "1",
            "-pix_fmt",
            "yuv420p",
        ]
        return video_input, video_codec

    def _encode(self):
        process = None
        try:
            video_input, video_codec = self._video_options()
            audio_input, output = self._mux_options(self._expected_frames)
            with tempfile.TemporaryFile() as errors:
                command = ["ffmpeg", "-nostdin", "-v", "error", "-y", *video_input, *audio_input, *video_codec, *output, self.temporary_path]
                process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
                self._process = process
                try:
                    while True:
                        frames = self._queue.get()
                        if frames is None:
                            break
                        process.stdin.write(frames.numpy().tobytes())
                finally:
                    process.stdin.close()
                code = process.wait()
                if code:
                    errors.seek(0)
                    raise RuntimeError(f"FFmpeg exited with {code}: {errors.read().decode(errors='replace')[-4000:]}")
        except BaseException as error:
            self._error = error
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

    def set_audio(self, waveform, sample_rate, *, num_frames=None):
        """Supply the final frame count before starting the encoder to mux audio in one pass."""
        if self._thread is not None and (self._expected_frames is not None or num_frames is not None):
            raise RuntimeError("Single-pass audio must be set before the encoder starts")
        if sample_rate <= 0:
            raise ValueError("Audio sample rate must be positive")
        waveform = waveform.detach()
        if waveform.ndim == 3 and waveform.shape[0] == 1:
            waveform = waveform[0]
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.ndim != 2 or waveform.shape[0] not in (1, 2):
            raise ValueError("Streaming audio must have shape [channels,samples], with one or two channels")
        if num_frames is not None:
            waveform = waveform[:, : math.ceil(num_frames * sample_rate / self.fps)]
        # Copy a trimmed soundtrack so the writer can release the full recording.
        samples = waveform.T.to(device="cpu", dtype=torch.float32, memory_format=torch.contiguous_format, copy=num_frames is not None)
        self._audio = samples, sample_rate
        self._expected_frames = num_frames

    def _mux_options(self, num_frames):
        if num_frames is None:
            return [], ["-an", "-movflags", "+frag_keyframe+empty_moov+default_base_moof", "-frag_duration", "1000000", "-flush_packets", "1"]

        samples, sample_rate = self._audio
        audio_path = self.temporary_path.with_name("audio.f32")
        samples.numpy().tofile(audio_path)
        audio_input = ["-f", "f32le", "-ar", str(sample_rate), "-ac", str(samples.shape[1]), "-i", audio_path]
        # Trim only audio so the final video packets are always retained.
        audio_filter = f"apad,atrim=duration={num_frames / self.fps},asetpts=PTS-STARTPTS"
        return audio_input, ["-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-af", audio_filter, "-movflags", "+faststart"]

    def close(self):
        with self.finish() as video:
            if video is not None:
                publish_video(video, self.path)

    @contextmanager
    def finish(self):
        """Drain the encoder and keep the completed video available for final processing."""
        if self._closed:
            self._raise_error()
            yield None
            return
        self._closed = True
        with self._directory:
            if self._thread is not None:
                self._put(None)
                self._thread.join()
                self._raise_error()
            if self._expected_frames is not None and self.frames != self._expected_frames:
                self._error = ValueError(f"Expected {self._expected_frames} video frames, received {self.frames}")
                raise self._error
            if self._thread is None:
                yield None
                return
            video_path = self.temporary_path
            if self._audio is not None and self._expected_frames is None:
                # Some runners produce the soundtrack only after video encoding.
                audio_input, output = self._mux_options(self.frames)
                video_path = self.temporary_path.with_name("muxed.mp4")
                command = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", self.temporary_path, *audio_input, "-c:v", "copy", *output, video_path]
                subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            yield video_path

    def abort(self):
        self._closed = True
        process = self._process
        if process is not None and process.poll() is None:
            process.terminate()
        # Discard queued output on cancellation rather than encoding the rest
        # of a failed request. Wake a worker that is waiting for another chunk.
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put_nowait(None)
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5)
            if self._thread.is_alive() and self._process is not None:
                self._process.kill()
                self._thread.join(timeout=5)
        self._directory.cleanup()


def video_chunk_to_uint8(pixels, *, value_range=(-1, 1)):
    """Convert a decoded [1,3,F,H,W] chunk to contiguous [F,H,W,3] RGB on its device."""
    if pixels.ndim != 5 or pixels.shape[:2] != (1, 3):
        raise ValueError("BCTHW video output requires shape [1,3,F,H,W]")
    pixels = pixels.detach()[0].permute(1, 2, 3, 0)
    if pixels.dtype != torch.uint8:
        low, high = value_range
        if high <= low:
            raise ValueError("Video value range must be increasing")
        pixels = ((pixels.float() - low) * (255 / (high - low))).clamp_(0, 255).round_().to(torch.uint8)
    return pixels.contiguous()
