import tempfile
import unittest
import wave
from pathlib import Path

import av
import torch

from lightx2v.utils.video_io import save_video


class SaveVideoTest(unittest.TestCase):
    def test_mp4_with_external_wav(self):
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "audio.wav"
            output = Path(directory) / "result.mp4"
            with wave.open(str(audio), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(bytes(4000 * 2))

            frames = torch.zeros((4, 16, 16, 3), dtype=torch.uint8)
            save_video(frames, output, 16, method="ffmpeg", audio_path=audio)

            with av.open(str(output)) as video:
                self.assertEqual(len(video.streams.audio), 1)
                self.assertEqual(sum(1 for _ in video.decode(video=0)), len(frames))
            self.assertCountEqual(Path(directory).iterdir(), [audio, output])
