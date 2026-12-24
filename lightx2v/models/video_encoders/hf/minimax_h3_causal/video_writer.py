import queue
import threading
from pathlib import Path
from uuid import uuid4

import av
import torch

from lightx2v.models.networks.minimax_h3.packing import FRAMES_PER_CHUNK
from lightx2v.utils.ltx2_media_io import _prepare_audio_stream, _write_audio, add_x264_stream
from lightx2v.utils.video_io import DEFAULT_X264_OPTIONS


class MiniMaxH3StreamingVideoWriter:
    """Encode CPU RGB as it arrives, reusing three chunk-sized host buffers."""

    def __init__(self, output_path, num_frames, fps, *, audio_sampling_rate, pinned_memory=False, video_codec_options=DEFAULT_X264_OPTIONS):
        self.output_path = output_path
        path = Path(output_path)
        self.temporary_path = path.with_name(f".{path.stem}.{uuid4().hex}.streaming.mp4")
        self.num_frames = num_frames
        self.fps = fps
        self.audio = None
        self.audio_sampling_rate = audio_sampling_rate
        self.pinned_memory = pinned_memory
        self.video_codec_options = video_codec_options
        self.buffers = []
        self.available = queue.SimpleQueue()
        # The three available slots bound RGB in flight, including the encoder's
        # current chunk. A control message can always wake the consumer.
        self.pending = queue.SimpleQueue()
        self.cancelled = threading.Event()
        self.thread = None
        self.error = None
        self.on_rgb_ready = None

    def write(self, rgb):
        # Report encoder errors at finish(), once all ranks leave DiT collectives.
        if self.error is not None:
            return
        if self.thread is None:
            b, c, _, h, w = rgb.shape
            if b != 1 or c != 3:
                raise ValueError(f"MiniMax-H3 MP4 output requires one RGB video, got {tuple(rgb.shape)}")
            self.buffers = [torch.empty((b, c, FRAMES_PER_CHUNK, h, w), dtype=torch.uint8, memory_format=torch.channels_last_3d, pin_memory=self.pinned_memory) for _ in range(3)]
            for index in range(len(self.buffers)):
                self.available.put(index)
            thread = threading.Thread(target=self.consume, name="h3-video-encoder")
            thread.start()
            self.thread = thread
        index = self.available.get()
        if index is None:
            return
        frames = rgb.shape[2]
        output = self.buffers[index][:, :, :frames]
        if rgb.device.type == "npu":
            # Ascend D2H copy_ can ignore the host channels_last_3d strides and
            # write planar bytes. Copy contiguous [B, F, H, W, RGB] on both sides.
            output.permute(0, 2, 3, 4, 1).copy_(rgb.permute(0, 2, 3, 4, 1).contiguous())
        else:
            output.copy_(rgb)
        if self.on_rgb_ready is not None:
            # The callback borrows this slot synchronously. A consumer retaining
            # RGB after returning must copy it before the encoder reuses the slot.
            try:
                self.on_rgb_ready(output)
            except Exception as error:
                self.error = error
                self.available.put(index)
                return
        self.pending.put((index, frames))

    def _encode_audio(self, container, stream):
        if self.audio.sampling_rate != self.audio_sampling_rate:
            raise ValueError("Streaming AV output requires audio at the declared sampling rate")
        _write_audio(container, stream, self.audio)

    def consume(self):
        try:
            self.temporary_path.parent.mkdir(parents=True, exist_ok=True)
            with av.open(str(self.temporary_path), mode="w") as container:
                height, width = self.buffers[0].shape[-2:]
                stream = add_x264_stream(container, self.fps, width, height, self.video_codec_options)
                # MP4 streams must exist before the first video packet is muxed.
                audio_stream = _prepare_audio_stream(container, self.audio_sampling_rate)
                # Parallel VAE can supply audio before the first frame. Causal supplies it before EOS.
                audio_ready = self.audio is not None
                if audio_ready:
                    self._encode_audio(container, audio_stream)
                encoded_frames = 0
                while True:
                    item = self.pending.get()
                    if self.cancelled.is_set():
                        return
                    if item is None:
                        break
                    index, frames = item
                    try:
                        chunk = self.buffers[index][0, :, :frames].permute(1, 2, 3, 0)
                        for frame_array in chunk.numpy():
                            frame = av.VideoFrame.from_ndarray(frame_array, format="rgb24")
                            container.mux(stream.encode(frame))
                        encoded_frames += frames
                    finally:
                        self.available.put(index)
                if encoded_frames != self.num_frames:
                    raise RuntimeError(f"Expected {self.num_frames} video frames, received {encoded_frames}")
                container.mux(stream.encode())
                if not audio_ready:
                    self._encode_audio(container, audio_stream)
        except BaseException as error:
            if self.error is None:
                self.error = error
            # Wake a producer waiting for a free RGB buffer.
            self.available.put(None)

    def finish(self):
        self.pending.put(None)
        self.thread.join()
        if self.error is not None:
            raise self.error
        # Publish only a complete file; failed requests leave existing output intact.
        self.temporary_path.replace(self.output_path)

    def close(self):
        """Wake and join the consumer even when inference fails or is cancelled."""
        self.cancelled.set()
        if self.thread is not None:
            self.pending.put(None)
            self.thread.join()
        self.buffers.clear()
        self.audio = None
        self.on_rgb_ready = None
        self.error = None
        self.temporary_path.unlink(missing_ok=True)
