import ctypes
import threading
import time

import numpy as np
import torch
from loguru import logger
from scipy.signal import resample

from lightx2v.utils.audio_io import float_to_pcm16
from lightx2v.utils.va_recorder import trim_stream_buffer


class X264VARecorder:
    def __init__(
        self,
        whip_shared_path: str,
        livestream_url: str,
        fps: float = 16.0,
        sample_rate: int = 16000,
        slice_frame: int = 1,
        prev_frame: int = 1,
    ):
        self.worker_thread = None
        assert livestream_url.startswith("http"), "X264VARecorder only supports WHIP HTTP livestreams"
        assert slice_frame >= prev_frame, "Slice frame must be at least the previous frame count"
        self.livestream_url = livestream_url
        self.fps = fps
        self.sample_rate = sample_rate
        self.slice_frame = slice_frame
        self.prev_frame = prev_frame
        self.width = self.height = None
        self.realtime = True

        self.whip_shared_path = whip_shared_path
        self.whip_shared_lib = None
        self.whip_shared_handle = None
        self.target_sample_rate = 48000
        self.target_samples_per_frame = round(self.target_sample_rate / self.fps)
        self.target_chunks_per_frame = self.target_samples_per_frame * 2

        self.stream_buffer = []
        self._condition = threading.Condition()
        self._stopping = False
        self._aborted = threading.Event()
        self._error = None

    def worker(self):
        frame_interval = 1 / self.fps
        playback_end = 0
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self.stream_buffer or self._stopping)
                    if not self.stream_buffer:
                        break
                    images, audios, _, _ = self.stream_buffer.pop(0)

                for image, audio in zip(images, audios):
                    if self._aborted.is_set():
                        return
                    start = time.monotonic()
                    audio_ptr = audio.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))
                    self.whip_shared_lib.pushWhipRawAudioFrame(self.whip_shared_handle, audio_ptr, self.target_samples_per_frame)
                    if self._aborted.is_set():
                        return
                    video_ptr = image.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
                    self.whip_shared_lib.pushWhipRawVideoFrame(self.whip_shared_handle, video_ptr, self.width, self.height)
                    if self._aborted.wait(start + frame_interval - time.monotonic()):
                        return
                playback_end = time.monotonic() + 3

            # Allow the last frames to play out on a normal stop.
            self._aborted.wait(playback_end - time.monotonic())
        except Exception as exc:
            with self._condition:
                self._error = exc
                self.stream_buffer.clear()
            logger.exception("WHIP stream failed")
        finally:
            # The worker owns the handle even if the caller times out during a native call.
            self._destroy_stream()

    def _destroy_stream(self):
        try:
            self.whip_shared_lib.destroyWhipStream(self.whip_shared_handle)
        except Exception as exc:
            if self._error is None:
                self._error = exc
        finally:
            self.whip_shared_handle = None
            self.whip_shared_lib = None

    def start_libx264_whip_shared_api(self, width: int, height: int):
        self.whip_shared_lib = ctypes.CDLL(self.whip_shared_path)

        # define function argtypes and restype
        self.whip_shared_lib.initWhipStream.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        self.whip_shared_lib.initWhipStream.restype = ctypes.c_void_p

        self.whip_shared_lib.pushWhipRawAudioFrame.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int16), ctypes.c_int]
        self.whip_shared_lib.pushWhipRawVideoFrame.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int]

        self.whip_shared_lib.destroyWhipStream.argtypes = [ctypes.c_void_p]

        whip_url = ctypes.c_char_p(self.livestream_url.encode("utf-8"))
        self.whip_shared_handle = ctypes.c_void_p(self.whip_shared_lib.initWhipStream(whip_url, 1, 1, 0, width, height))
        if not self.whip_shared_handle:
            raise RuntimeError("Failed to initialize WHIP stream")

    def convert_data(self, audios, images):
        samples = audios.float().cpu().numpy().reshape(-1)
        expected = len(images) * self.sample_rate / self.fps
        target = len(images) * self.target_samples_per_frame
        # Correct sample rounding without stretching speech to cover missing audio.
        if abs(len(samples) - expected) < 1:
            count = target
        else:
            logger.warning("WHIP expected {} audio samples, got {}", round(expected), len(samples))
            count = round(len(samples) * self.target_sample_rate / self.sample_rate)

        resampled = resample(samples, count)[:target] if count else np.empty(0, dtype=np.float32)
        if len(resampled) < target:
            resampled = np.pad(resampled, (0, target - len(resampled)))
        mono = float_to_pcm16(torch.from_numpy(resampled)).numpy()
        stereo_audios = np.repeat(mono, 2)
        image_datas = (images * 255).clamp(0, 255).to(torch.uint8).cpu().contiguous().numpy()
        return stereo_audios, image_datas

    def start(self, width: int, height: int):
        self.set_video_size(width, height)

    def set_video_size(self, width: int, height: int):
        if self._error is not None:
            raise self._error
        if self._stopping:
            raise RuntimeError("WHIP stream has stopped")
        if self.width is not None:
            assert self.width == width and self.height == height, "Video size already set"
            return

        self.start_libx264_whip_shared_api(width, height)
        try:
            thread = threading.Thread(target=self.worker)
            thread.start()
        except BaseException:
            self._destroy_stream()
            raise
        self.worker_thread = thread
        self.width, self.height = width, height

    def buffer_stream(self, images: torch.Tensor, audios: torch.Tensor, gen_video: torch.Tensor, valid_duration=1e9):
        N, height, width, C = images.shape
        assert N % self.slice_frame == 0, "Video frames must be divisible by slice_frame"
        assert C == 3, "Input must be [N, H, W, C] with C=3"
        audio_datas, image_datas = self.convert_data(audios, images)
        audio_frames = audio_datas.reshape(N, self.target_chunks_per_frame)
        valid_samples = round(valid_duration * self.sample_rate)

        segments = []
        for i in range(0, N, self.slice_frame):
            end_frame = i + self.slice_frame
            can_truncate = round(i * self.sample_rate / self.fps) >= valid_samples
            gen = gen_video[:, :, (end_frame - self.prev_frame) : end_frame]
            segments.append([image_datas[i:end_frame], audio_frames[i:end_frame], gen, can_truncate])

        with self._condition:
            self.set_video_size(width, height)
            self.stream_buffer.extend(segments)
            self._condition.notify()

    def get_buffer_stream_size(self):
        with self._condition:
            return len(self.stream_buffer)

    def truncate_stream_buffer(self, size: int):
        with self._condition:
            return trim_stream_buffer(self.stream_buffer, size)

    def stop(self, wait=True):
        with self._condition:
            thread = self.worker_thread
            if thread is None:
                return
            self._stopping = True
            if not wait:
                self._aborted.set()
                self.stream_buffer.clear()
            self._condition.notify()
            # Include the slice currently being sent in the playback budget.
            remaining = (len(self.stream_buffer) + 1) * self.slice_frame / self.fps if wait else 0

        thread.join(timeout=remaining + 5)
        if thread.is_alive():
            with self._condition:
                self._aborted.set()
                self.stream_buffer.clear()
            raise TimeoutError("WHIP worker did not stop in time")
        self.worker_thread = None
        if self._error is not None:
            raise self._error

    def abort(self):
        try:
            self.stop(wait=False)
        except Exception as exc:
            logger.warning("Failed to stop WHIP stream: {}", exc)

    def __del__(self):
        if self.worker_thread is not None and not self._stopping:
            self.abort()
