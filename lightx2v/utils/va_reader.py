import queue
import signal
import subprocess
import threading
from contextlib import suppress

import numpy as np
import torch
import torch.distributed as dist
from loguru import logger


def broadcast_audio_data(data, buffer, size, src):
    """Broadcast one fixed-size PCM segment, including a missing segment on reader failure."""
    source = dist.get_rank() == src
    if source:
        size.fill_(len(data) if data is not None else -1)
    dist.broadcast(size, src=src)
    nbytes = size.item()
    if nbytes == -1:
        return None
    if nbytes != buffer.numel():
        raise ValueError(f"Expected {buffer.numel()} audio bytes, got {nbytes}")
    if source:
        buffer.copy_(torch.frombuffer(bytearray(data), dtype=torch.uint8))
    dist.broadcast(buffer, src=src)
    return data if source else buffer.cpu().numpy().tobytes()


def pcm_to_float(data):
    if data is None:
        return None
    return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0


class VAReader:
    def __init__(
        self,
        rank: int,
        world_size: int,
        stream_url: str,
        segment_duration: float = 5.0,
        sample_rate: int = 16000,
        audio_channels: int = 1,
        buffer_size: int = 1,
        prev_duration: float = 0.3125,
        target_rank: int = 0,
    ):
        self.ffmpeg_process = None
        self.audio_thread = None
        if audio_channels != 1:
            raise ValueError("VAReader only supports mono audio")

        self.rank = rank
        self.world_size = world_size
        self.stream_url = stream_url
        self.segment_duration = segment_duration
        self.sample_rate = sample_rate
        self.audio_channels = audio_channels
        # int16 = 2 bytes
        self.chunk_size = int(self.segment_duration * self.sample_rate) * 2
        self.prev_size = int(prev_duration * self.sample_rate) * 2
        if not 0 <= self.prev_size < self.chunk_size:
            raise ValueError(f"Expected 0 <= overlap < segment size, got {self.prev_size} and {self.chunk_size} bytes")

        self.audio_queue = queue.Queue(maxsize=buffer_size)
        self.target_rank = target_rank % self.world_size

        self.size_tensor = torch.empty(1, dtype=torch.int32, device="cuda")
        self.audio_tensor = torch.zeros(self.chunk_size, dtype=torch.uint8, device="cuda")

        logger.info(f"VAReader initialized for stream: {self.stream_url} target_rank: {self.target_rank}")
        logger.info(f"Audio duration per chunk: {self.segment_duration}s, sample rate: {self.sample_rate}Hz")

    def start(self):
        if self.rank == self.target_rank:
            if self.stream_url.startswith("rtmp://"):
                command = self._rtmp_command()
            elif self.stream_url.startswith("http"):
                command = self._whep_command()
            else:
                raise Exception(f"Unsupported stream URL: {self.stream_url}")
            self.ffmpeg_process = subprocess.Popen(command, stdout=subprocess.PIPE)
            thread = threading.Thread(target=self.audio_worker, daemon=True)
            thread.start()
            self.audio_thread = thread
            logger.info(f"VAReader {self.rank}/{self.world_size} started successfully")

    def _rtmp_command(self):
        return ["ffmpeg", "-loglevel", "error", "-i", self.stream_url, "-vn", "-ar", str(self.sample_rate), "-ac", str(self.audio_channels), "-f", "s16le", "-"]

    def _whep_command(self):
        return [
            "gst-launch-1.0",
            "-q",
            "whepsrc",
            f"whep-endpoint={self.stream_url}",
            "video-caps=none",
            "!rtpopusdepay",
            "!opusdec",
            "plc=false",
            "!audioconvert",
            "!audioresample",
            f"!audio/x-raw,format=S16LE,channels={self.audio_channels},rate={self.sample_rate}",
            "!fdsink",
            "fd=1",
        ]

    def audio_worker(self):
        overlap = b""
        try:
            with self.ffmpeg_process.stdout as stream:
                while True:
                    read_size = self.chunk_size - len(overlap)
                    data = stream.read(read_size)
                    if len(data) != read_size:
                        break

                    audio_data = overlap + data
                    if self.prev_size:
                        overlap = audio_data[-self.prev_size :]

                    try:
                        self.audio_queue.put_nowait(audio_data)
                    except queue.Full:
                        # The consumer may have taken the oldest segment since put_nowait().
                        with suppress(queue.Empty):
                            self.audio_queue.get_nowait()
                            logger.warning("Audio queue full, discarded oldest chunk")
                        self.audio_queue.put_nowait(audio_data)
        except Exception:
            logger.exception("Audio pull worker failed")

    def get_audio_segment(self, timeout: float = 1.0):
        audio_data = None
        if self.rank == self.target_rank:
            try:
                audio_data = self.audio_queue.get(timeout=timeout)
            except queue.Empty:
                logger.warning("Timed out waiting for audio segment")
        if self.world_size > 1:
            audio_data = broadcast_audio_data(audio_data, self.audio_tensor, self.size_tensor, self.target_rank)
        return pcm_to_float(audio_data), self.segment_duration

    def stop(self):
        process = self.ffmpeg_process
        if process is None:
            return

        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

        if self.audio_thread is None:
            # Thread startup failed before the worker took ownership of stdout.
            process.stdout.close()
        else:
            self.audio_thread.join(timeout=5)
            if self.audio_thread.is_alive():
                logger.error("Audio pull thread did not stop gracefully")
                return
            self.audio_thread = None

        self.ffmpeg_process = None
        self.audio_queue = None

    def __del__(self):
        self.stop()
