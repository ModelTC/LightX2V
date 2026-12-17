"""CPU smoke tests for MP4 output, with no model weights."""

import av
import imageio_ffmpeg
import torch

from lightx2v.models.video_encoders.hf.minimax_h3_causal.video_writer import MiniMaxH3StreamingVideoWriter
from lightx2v.utils.ltx2_media_io import Audio, encode_video
from lightx2v.utils.video_io import write_rgb_video


def check_video(path, *, audio):
    with path.open("rb") as file:
        while True:
            size = int.from_bytes(file.read(4), "big")
            kind = file.read(4)
            assert size >= 8
            assert kind != b"mdat", "media data precedes the MP4 index"
            if kind == b"moov":
                break
            file.seek(size - 8, 1)

    with av.open(str(path)) as container:
        assert len(container.streams.audio) == int(audio)
        assert len(list(container.decode(video=0))) == 4
    if audio:
        with av.open(str(path)) as container:
            assert next(container.decode(audio=0)).samples > 0


def test_silent_rgb_mp4(tmp_path):
    path = tmp_path / "silent.mp4"
    frames = torch.zeros(4, 32, 32, 3, dtype=torch.uint8)
    write_rgb_video(frames.numpy(), str(path), 24, ffmpeg_exe=imageio_ffmpeg.get_ffmpeg_exe())
    check_video(path, audio=False)


def test_minimax_mp4(tmp_path):
    path = tmp_path / "av.mp4"
    audio = Audio(torch.zeros(2, 8000), 48000)
    encode_video(torch.zeros(4, 32, 32, 3, dtype=torch.uint8), 24, audio, str(path), 1, show_progress=False)
    check_video(path, audio=True)


def test_minimax_streaming_mp4(tmp_path):
    path = tmp_path / "stream.mp4"
    writer = MiniMaxH3StreamingVideoWriter(str(path), 4, 24, audio_sampling_rate=48000)
    try:
        writer.write(torch.zeros(1, 3, 4, 32, 32, dtype=torch.uint8))
        writer.finish(Audio(torch.zeros(2, 8000), 48000))
    finally:
        writer.close()
    check_video(path, audio=True)
