"""Audio loading, sample windows and stereo AAC encoding."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    import av


@dataclass(frozen=True)
class Audio:
    """Waveform samples and their sampling rate in Hz."""

    waveform: torch.Tensor
    sampling_rate: int

    def to(self, **kwargs: object) -> Audio:
        return replace(self, waveform=self.waveform.to(**kwargs))


@cache
def _torchaudio_decode_available() -> bool:
    try:
        import torchcodec  # noqa: F401
    except (ImportError, OSError, RuntimeError):
        # A torchcodec install without compatible FFmpeg libraries cannot decode.
        return False
    return True


def float_to_pcm16(audio: torch.Tensor) -> torch.Tensor:
    # FP16 and BF16 round +32767 to +32768, which wraps to negative int16.
    pcm = torch.round(audio.float() * 32767)
    return pcm.clamp(-32768, 32767).to(torch.int16)


def load_audio_file(uri: str | os.PathLike, frame_offset: int = 0, num_frames: int = -1, channels_first: bool = True) -> tuple[torch.Tensor, int]:
    """Read [channels, samples] by default or [samples, channels] when channels_first=False.

    Negative offsets start at zero. A length of -1 reads to EOF.
    """
    frame_offset = max(frame_offset, 0)
    if _torchaudio_decode_available():
        import torchaudio as ta

        return ta.load(uri, frame_offset=frame_offset, num_frames=num_frames, channels_first=channels_first)

    import soundfile as sf

    data, sample_rate = sf.read(uri, start=frame_offset, frames=num_frames, always_2d=True, dtype="float32")
    return torch.from_numpy(data.T.copy() if channels_first else data), sample_rate


_INT_FORMAT_MAX: dict[str, float] = {
    "u8": 128.0,
    "u8p": 128.0,
    "s16": 32768.0,
    "s16p": 32768.0,
    "s32": 2147483648.0,
    "s32p": 2147483648.0,
}


def _audio_frame_to_float(frame: av.AudioFrame) -> np.ndarray:
    """Convert an audio frame to a float32 ndarray with values in [-1, 1] and shape (channels, samples)."""
    fmt = frame.format.name
    arr = frame.to_ndarray().astype(np.float32)
    if fmt in ("u8", "u8p"):
        arr = arr - 128.0
    if fmt in _INT_FORMAT_MAX:
        arr = arr / _INT_FORMAT_MAX[fmt]
    if not frame.format.is_planar:
        # Interleaved formats have shape (1, samples * channels) — reshape to (channels, samples).
        channels = len(frame.layout.channels)
        arr = arr.reshape(-1, channels).T
    return arr


def decode_audio_from_file(path: str, start_time: float = 0.0, max_duration: float | None = None) -> Audio | None:
    """Decode a window in seconds from the first sample as CPU [channels, samples]."""
    import av

    with av.open(path) as container:
        if not container.streams.audio:
            return None
        stream = container.streams.audio[0]
        sample_rate = stream.rate
        # Count samples because stream timestamps can start late or use a coarse time base.
        skip = max(0, round(start_time * sample_rate))
        remaining = None if max_duration is None else round(max_duration * sample_rate)
        if remaining is not None and remaining <= 0:
            return None
        samples = []
        for frame in container.decode(stream):
            if skip >= frame.samples:
                skip -= frame.samples
                continue
            chunk = _audio_frame_to_float(frame)[..., skip:]
            skip = 0
            samples.append(chunk[..., :remaining])
            if remaining is not None:
                remaining -= samples[-1].shape[-1]
                if remaining == 0:
                    break

    if not samples:
        return None
    audio = np.concatenate(samples, axis=-1)
    return Audio(waveform=torch.from_numpy(audio), sampling_rate=sample_rate)


def add_aac_stream(container: av.container.Container, sample_rate: int) -> av.audio.AudioStream:
    """Declare the stereo track before muxing any video packets."""
    stream = container.add_stream("aac", rate=sample_rate)
    stream.codec_context.layout = "stereo"
    stream.codec_context.time_base = Fraction(1, sample_rate)
    return stream


def write_stereo_audio(container: av.container.Container, stream: av.audio.AudioStream, audio: Audio) -> None:
    """Encode one complete [2, samples] or [samples, 2] waveform and flush the track."""
    import av

    samples = audio.waveform
    if samples.ndim != 2 or 2 not in samples.shape:
        raise ValueError(f"Expected samples with 2 channels; got shape {samples.shape}.")
    if samples.shape[1] != 2:
        samples = samples.T

    # The existing AAC path truncates samples, while float_to_pcm16 rounds them.
    if samples.dtype != torch.int16:
        samples = (samples.float().clamp(-1.0, 1.0) * 32767.0).to(torch.int16)
    frame = av.AudioFrame.from_ndarray(samples.contiguous().view(1, -1).cpu().numpy(), format="s16", layout="stereo")
    frame.sample_rate = audio.sampling_rate
    frame.pts = 0
    container.mux(stream.encode(frame))
    container.mux(stream.encode())
