import threading
import time
from collections import deque
from contextlib import ExitStack
from pathlib import Path

import torch
from loguru import logger

from lightx2v.utils.video_io import atomic_video_output
from lightx2v.utils.video_recorder import VideoRecorder


class StreamBufferMixin:
    """Queue editable slices until the sender takes ownership of them."""

    def _init_stream_buffer(self, slice_frame, prev_frame):
        assert slice_frame >= prev_frame, "Slice frame must be at least the previous frame count"
        self.slice_frame = slice_frame
        self.prev_frame = prev_frame
        self.stream_buffer = deque()
        self._condition = threading.Condition()
        self._stopping = False

    def buffer_stream(self, images: torch.Tensor, audios: torch.Tensor, gen_video: torch.Tensor, valid_duration: float):
        frames, height, width, channels = images.shape
        assert frames % self.slice_frame == 0, "Video frames must be divisible by slice_frame"
        assert channels == 3, "Input must be [N, H, W, C] with C=3"
        images, audios = self._prepare_stream(images, audios)
        # WHIP groups stereo samples by video frame. FFmpeg takes a flat mono stream.
        audio_by_frame = audios.ndim == 2
        # Duration may have crossed a float32 broadcast. Compare at source sample precision.
        valid_samples = round(valid_duration * self.sample_rate)
        segments = []
        audio_start = 0
        for start in range(0, frames, self.slice_frame):
            end = start + self.slice_frame
            # Leave the last sample boundary open to include any rounding remainder.
            audio_end = round(end * self.sample_rate / self.fps) if end < frames else None
            audio = audios[start:end] if audio_by_frame else audios[audio_start:audio_end]
            gen = gen_video[:, :, end - self.prev_frame : end]
            segments.append([images[start:end], audio, gen, audio_start >= valid_samples])
            audio_start = audio_end

        with self._condition:
            self.set_video_size(width, height)
            self.stream_buffer.extend(segments)
            self._condition.notify()

    def get_buffer_stream_size(self):
        with self._condition:
            return len(self.stream_buffer)

    def truncate_stream_buffer(self, size: int):
        """Drop only trailing silence and protect the slice used to resume inference."""
        with self._condition:
            buffer = self.stream_buffer
            while buffer and len(buffer) > size and buffer[-1][3]:
                buffer.pop()
            if not buffer:
                return None
            buffer[-1][3] = False
            return buffer[-1][2]


class VARecorder(StreamBufferMixin, VideoRecorder):
    def __init__(self, livestream_url: str | Path, fps: float, sample_rate: int, slice_frame: int, prev_frame: int):
        super().__init__(livestream_url, fps, sample_rate=sample_rate)
        self._init_stream_buffer(slice_frame, prev_frame)
        self._output = ExitStack()
        self.schedule_thread = None

    def start(self, width: int, height: int):
        duration = 1.0
        frames = int(self.fps * duration)
        samples = int(self.sample_rate * (frames / self.fps))
        tensor = torch.zeros((frames, height, width, 3), dtype=torch.float16)
        self.pub_livestream(tensor, torch.zeros(samples, dtype=torch.float16))
        time.sleep(duration)

    def set_video_size(self, width: int, height: int):
        if self._stopping:
            raise RuntimeError("Stream has stopped")
        if not self.realtime and self.width is None:
            # The first batch starts a local recording. Only a successful stop publishes it.
            self.livestream_url = self._output.enter_context(atomic_video_output(self.livestream_url))
        super().set_video_size(width, height)
        if self.realtime and self.schedule_thread is None:
            thread = threading.Thread(target=self.schedule_stream_buffer)
            thread.start()
            self.schedule_thread = thread

    def _check_audio_length(self, images, audios):
        audio_frames = round(audios.numel() * self.fps / self.sample_rate)
        if audio_frames != len(images):
            logger.warning(f"Video and audio frames mismatch, {len(images)} vs {audio_frames}")

    def _prepare_stream(self, images, audios):
        self._check_audio_length(images, audios)
        return images, audios.flatten()

    def pub_livestream(self, images: torch.Tensor, audios: torch.Tensor):
        _, height, width, channels = images.shape
        assert channels == 3, "Input must be [N, H, W, C] with C=3"
        self._check_audio_length(images, audios)
        self.set_video_size(width, height)
        self._enqueue(images, audios)

    def schedule_stream_buffer(self):
        interval = self.slice_frame / self.fps
        next_send = 0
        with self._condition:
            try:
                while True:
                    self._condition.wait_for(lambda: self.stream_buffer or self._stopping)
                    if not self.stream_buffer:
                        return
                    if self._error is not None:
                        break
                    delay = next_send - time.monotonic()
                    if delay > 0:
                        # Leave the slice available for truncation until it is due.
                        self._condition.wait(timeout=delay)
                        continue
                    images, audios, _, _ = self.stream_buffer.popleft()
                    self._enqueue(images, audios)
                    next_send = time.monotonic() + interval
            except Exception as exc:
                if self._error is None:
                    self._error = exc
            # A failed sender cannot drain these slices. Don't leave the controller waiting.
            self.stream_buffer.clear()

    def stop(self, wait=True):
        if self.schedule_thread is not None:
            with self._condition:
                self._stopping = True
                if not wait or self._error is not None:
                    self.stream_buffer.clear()
                remaining = len(self.stream_buffer) * self.slice_frame / self.fps
                self._condition.notify()
            self.schedule_thread.join(timeout=remaining + 5)
            if self.schedule_thread.is_alive():
                with self._condition:
                    self.stream_buffer.clear()
                    self._condition.notify()
                if self._error is None:
                    self._error = TimeoutError("Stream scheduler did not stop in time")
            self.schedule_thread = None

        with self._output:
            return super().stop(wait=wait)
