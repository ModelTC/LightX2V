"""Audio file loading compatible with torchaudio 2.9+ (torchcodec) and legacy backends."""

from __future__ import annotations

import os
from functools import cache

import torch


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
