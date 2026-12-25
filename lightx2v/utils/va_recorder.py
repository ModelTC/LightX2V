import threading
import time
from collections import deque
from contextlib import ExitStack
from pathlib import Path

import torch
from loguru import logger

from lightx2v.utils.video_io import atomic_video_output
from lightx2v.utils.video_recorder import VideoRecorder


def trim_stream_buffer(buffer, size):
    """Drop only silent trailing slices and keep the frame used to resume inference."""
    while buffer and len(buffer) > size and buffer[-1][3]:
        buffer.pop()
    if not buffer:
        return None
    buffer[-1][3] = False
    return buffer[-1][2]


class VARecorder(VideoRecorder):
    def __init__(self, livestream_url: str | Path, fps: float = 16.0, sample_rate: int = 16000, slice_frame: int = 1, prev_frame: int = 1):
        super().__init__(livestream_url, fps, sample_rate=sample_rate)
        self._output = ExitStack()
        self.stream_buffer = deque()
        self._condition = threading.Condition()
        self._stopping = False
        self.schedule_thread = None
        self.slice_frame = slice_frame
        self.prev_frame = prev_frame
        assert self.slice_frame >= self.prev_frame, "Slice frame must be greater than previous frame"

    def start(self, width: int, height: int):
        duration = 1.0
        frames = int(self.fps * duration)
        samples = int(self.sample_rate * (frames / self.fps))
        tensor = torch.zeros((frames, height, width, 3), dtype=torch.float16)
        self.pub_livestream(tensor, torch.zeros(samples, dtype=torch.float16))
        time.sleep(duration)

    def set_video_size(self, width: int, height: int):
        if not self.realtime and self.width is None:
            # The first batch starts a local recording. Only a successful stop publishes it.
            self.livestream_url = self._output.enter_context(atomic_video_output(self.livestream_url))
        super().set_video_size(width, height)
        if self.realtime and self.schedule_thread is None:
            thread = threading.Thread(target=self.schedule_stream_buffer)
            thread.start()
            self.schedule_thread = thread

    def _prepare_batch(self, images, audios):
        frames, height, width, channels = images.shape
        assert channels == 3, "Input must be [N, H, W, C] with C=3"
        audio_frames = round(audios.numel() * self.fps / self.sample_rate)
        if audio_frames != frames:
            logger.warning(f"Video and audio frames mismatch, {frames} vs {audio_frames}")
        self.set_video_size(width, height)

    def pub_livestream(self, images: torch.Tensor, audios: torch.Tensor):
        self._prepare_batch(images, audios)
        self._enqueue(images, audios)

    def buffer_stream(self, images: torch.Tensor, audios: torch.Tensor, gen_video: torch.Tensor, valid_duration=1e9):
        frames = len(images)
        assert frames % self.slice_frame == 0, "Video frames must be divisible by slice_frame"
        audios = audios.reshape(-1)
        # Duration may have crossed a float32 broadcast. Compare at sample precision.
        valid_samples = round(valid_duration * self.sample_rate)

        segments = []
        audio_start = 0
        for start in range(0, frames, self.slice_frame):
            end = start + self.slice_frame
            # The caller rounds absolute sample boundaries, so the last slice takes the remainder.
            audio_end = len(audios) if end == frames else round(end * self.sample_rate / self.fps)
            gen = gen_video[:, :, end - self.prev_frame : end]
            segments.append([images[start:end], audios[audio_start:audio_end], gen, audio_start >= valid_samples])
            audio_start = audio_end

        with self._condition:
            if self._stopping:
                raise RuntimeError("Stream has stopped")
            self._prepare_batch(images, audios)
            self.stream_buffer.extend(segments)
            self._condition.notify()

    def get_buffer_stream_size(self):
        with self._condition:
            return len(self.stream_buffer)

    def truncate_stream_buffer(self, size: int):
        with self._condition:
            return trim_stream_buffer(self.stream_buffer, size)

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
