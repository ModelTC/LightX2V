"""Queue video and optional PCM audio to FFmpeg over local TCP sockets."""

import os
import queue
import socket
import subprocess
import threading
import time
from pathlib import Path

import torch
from loguru import logger

from lightx2v.utils.audio_io import float_to_pcm16
from lightx2v.utils.video_io import get_videostream_metadata


def is_livestream(path: str | Path) -> bool:
    return isinstance(path, str) and path.startswith(("rtmp://", "http://", "https://"))


def _listen():
    listener = socket.create_server(("127.0.0.1", 0), backlog=1)
    listener.settimeout(0.5)
    listener.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return listener


class VideoRecorder:
    def __init__(self, livestream_url: str | Path, fps: float = 16.0, *, sample_rate: int | None = None):
        self.livestream_url = livestream_url
        self.fps = fps
        self.sample_rate = sample_rate
        self.ffmpeg_log_level = os.getenv("FFMPEG_LOG_LEVEL", "error")
        self.realtime = is_livestream(livestream_url)
        self.width = self.height = None
        self._submitted_frames = 0
        self._playback_end = 0.0
        self._stream_failed = threading.Event()
        self.ffmpeg_process = None
        self.returncode = None
        self._error = None
        self.video_socket = self.video_thread = None
        self.audio_socket = self.audio_thread = None
        self.video_queue = queue.Queue()
        self.audio_queue = queue.Queue() if self.sample_rate is not None else None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is None:
            self.stop()
        else:
            self.abort()

    def _stream(self, listener, batches, send):
        # FFmpeg can fail before connecting, e.g. when an encoder is unavailable.
        process = self.ffmpeg_process
        try:
            while process.poll() is None:
                try:
                    connection, _ = listener.accept()
                    break
                except socket.timeout:
                    continue
            else:
                raise RuntimeError(f"FFmpeg exited before connecting (exit code {process.returncode})")
            with connection:
                for batch in iter(batches.get, None):
                    send(connection, batch)
        except Exception as exc:
            # FFmpeg can exit successfully after receiving only a prefix of the stream.
            if self._error is None:
                self._error = exc
            self._stream_failed.set()

    def _send_video(self, connection, images):
        interval = 1.0 / self.fps
        for i, image in enumerate(images):
            start = time.monotonic()
            frame = (image * 255).clamp_(0, 255).to(torch.uint8).cpu().numpy()
            connection.sendall(frame.tobytes())
            # Audio/video batches are already paced by the segment scheduler.
            if self.realtime and (self.sample_rate is None or i + 1 < len(images)):
                time.sleep(max(0, interval - (time.monotonic() - start)))

    @staticmethod
    def _send_audio(connection, audio):
        connection.sendall(float_to_pcm16(audio).cpu().numpy().tobytes())

    def _local_output_options(self):
        options = ["-b:v", "4M", "-preset", "ultrafast"] if self.sample_rate is None else ["-preset", "medium"]
        return ["-pix_fmt", "yuv420p", *options, "-tune", "zerolatency", "-g", str(max(1, round(self.fps))), "-f", "mp4"]

    def _start_ffmpeg(self):
        local = not self.realtime
        whip = self.realtime and self.livestream_url.startswith("http")
        command = ["ffmpeg"]
        if self.realtime and self.sample_rate is not None:
            command.append("-re")
        if whip or (local and self.sample_rate is not None):
            # On rawvideo, nobuffer discards the first frame during probing.
            if self.sample_rate is not None:
                command.extend(["-fflags", "nobuffer"])
            command.extend(["-analyzeduration", "0", "-probesize", "32", "-flush_packets", "1"])

        if self.sample_rate is not None:
            command.extend(["-f", "s16le", "-ar", str(self.sample_rate), "-ac", "1"])
            if whip:
                command.extend(["-ch_layout", "mono"])
            command.extend(["-i", f"tcp://127.0.0.1:{self.audio_socket.getsockname()[1]}"])

        command.extend(["-f", "rawvideo"])
        if not local:
            command.append("-re")
        command.extend(["-pix_fmt", "rgb24"])
        if local:
            command.extend(["-color_range", "pc", "-colorspace", "rgb", "-color_primaries", "bt709", "-color_trc", "iec61966-2-1"])
        command.extend(["-r", str(self.fps), "-s", f"{self.width}x{self.height}", "-i", f"tcp://127.0.0.1:{self.video_socket.getsockname()[1]}"])

        if self.sample_rate is not None:
            command.extend(["-ar", "48000", "-c:a", "libopus", "-ac", "2"] if whip else ["-ar", "44100"])
        command.extend(["-c:v", "libx264"])
        if local:
            command.extend(self._local_output_options())
        else:
            command.extend(["-pix_fmt", "yuv420p", "-b:v", "2M", "-preset", "ultrafast", "-tune", "zerolatency", "-g", str(max(1, round(self.fps)))])
            if whip:
                command.extend(["-threads", "1", "-bf", "0"])
            command.extend(["-f", "whip" if whip else "flv"])
        command.extend([self.livestream_url, "-y", "-loglevel", self.ffmpeg_log_level])
        self.ffmpeg_process = subprocess.Popen(command)

    def start(self, width: int, height: int):
        self.pub_video(torch.zeros((int(self.fps), height, width, 3), dtype=torch.float16))
        time.sleep(1)

    def set_video_size(self, width: int, height: int):
        if self._error is not None:
            raise self._error
        if self.width is not None:
            assert self.width == width and self.height == height, "Video size already set"
            return
        self.width, self.height = width, height
        self.video_socket = _listen()
        if self.audio_queue is not None:
            self.audio_socket = _listen()

        self._start_ffmpeg()
        if self.audio_queue is not None:
            self.audio_thread = threading.Thread(target=self._stream, args=(self.audio_socket, self.audio_queue, self._send_audio))
            self.audio_thread.start()
        self.video_thread = threading.Thread(target=self._stream, args=(self.video_socket, self.video_queue, self._send_video))
        self.video_thread.start()

    def pub_video(self, images: torch.Tensor):
        _, height, width, channels = images.shape
        assert channels == 3, "Input must be [N, H, W, C] with C=3"
        self.set_video_size(width, height)
        self._enqueue(images)

    def _enqueue(self, images, audios=None):
        if audios is not None:
            self.audio_queue.put(audios)
        self.video_queue.put(images)
        if self.realtime:
            duration = len(images) / self.fps if audios is None else audios.numel() / self.sample_rate
            self._playback_end = max(time.monotonic(), self._playback_end) + duration
        else:
            self._submitted_frames += len(images)

    def _finish_ffmpeg(self):
        process = self.ffmpeg_process
        if process is None:
            return
        try:
            process.wait(timeout=10 if self.realtime else 30)
        except subprocess.TimeoutExpired:
            if self._error is None:
                self._error = TimeoutError("FFmpeg did not finish before shutdown")
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        self.returncode = process.returncode
        self.ffmpeg_process = None

    def stop(self, wait=True):
        if wait and self._playback_end and self._error is None:
            # Apply the playback grace period once, after all queued batches.
            self._stream_failed.wait(timeout=max(0, self._playback_end + 3 - time.monotonic()))
        self._playback_end = 0.0

        # Each worker signals EOF after draining its own queue.
        for pending in (self.audio_queue, self.video_queue):
            if pending is not None:
                pending.put(None)
        for thread in (self.audio_thread, self.video_thread):
            if thread is not None and thread.is_alive():
                thread.join(timeout=30)
                if thread.is_alive() and self._error is None:
                    self._error = TimeoutError(f"{thread.name} did not stop after 30s")

        local_recording = not self.realtime and self.ffmpeg_process is not None
        try:
            self._finish_ffmpeg()
        finally:
            for listener in (self.audio_socket, self.video_socket):
                if listener is not None:
                    listener.close()
            self.audio_socket = self.video_socket = None
            self.audio_queue = self.video_queue = None
        if self._error is not None:
            raise self._error
        if self.returncode:
            raise RuntimeError(f"FFmpeg exited with code {self.returncode}")
        if local_recording:
            # A successful FFmpeg exit can still leave an empty or truncated file.
            _, frame_count, _, _ = get_videostream_metadata(self.livestream_url)
            if not frame_count or frame_count != self._submitted_frames:
                raise RuntimeError(f"Expected {self._submitted_frames} video frames, got {frame_count}")
        return self.returncode

    def abort(self):
        """Discard queued frames without masking the original inference exception."""
        if self._error is None:
            self._error = RuntimeError("Recording aborted")
        process = self.ffmpeg_process
        try:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
        except OSError as exc:
            logger.warning("Failed to terminate FFmpeg: {}", exc)
        try:
            self.stop(wait=False)
        except Exception as exc:
            if exc is not self._error:
                logger.warning("Failed to clean up recording: {}", exc)

    def __del__(self):
        if self.video_socket is not None:
            self.abort()
