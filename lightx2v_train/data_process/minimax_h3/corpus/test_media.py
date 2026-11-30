"""Verify source-frame selection, audio boundaries and optional CUDA resize."""

import array
import importlib.util
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("corpus_media", Path(__file__).with_name("media.py"))
media = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(media)


class GeometryTests(unittest.TestCase):
    def test_area_and_aspect_ratio(self):
        self.assertEqual(media.choose_geometry(1920, 1080), (1344, 768))
        self.assertEqual(media.choose_geometry(1080, 1920), (768, 1344))
        self.assertEqual(media.choose_geometry(2048, 2048), (992, 992))
        for source in [(640, 360), (4096, 2160), (1440, 1080), (3840, 1920)]:
            w, h = media.choose_geometry(*source)
            self.assertEqual((w % 32, h % 32), (0, 0))
            self.assertLessEqual(w * h, media.MAX_PIXELS)
            self.assertLess(abs((w / h) / (source[0] / source[1]) - 1), .06)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg tools required")
class MediaRoundTripTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.source = cls.root / "delayed_audio.mp4"
        media._run([
            "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=30:duration=8",
            "-itsoffset", "1", "-f", "lavfi", "-i", "aevalsrc=if(between(t\\,1\\,4)\\,0.2*sin(2*PI*1000*t)\\,0):s=48000:d=6",
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-threads", "2", "-c:a", "aac", str(cls.source),
        ])

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def round_trip(self, device):
        destination = self.root / f"output_{device.replace(':', '_')}.mp4"
        start = 1.375
        result = media.transcode_segment(self.source, destination, start=start, end=start + media.CLIP_DURATION,
                                        width=160, height=96, num_frames=124, device=device)
        self.assertEqual((result["width"], result["height"], result["num_frames"]), (160, 96, 124))
        self.assertEqual((result["audio_sample_rate"], result["audio_channels"]), (32000, 2))
        self.assertEqual(result["padded_frames"], 0)
        self.assertEqual(result["content_frames"], 124)
        self.assertAlmostEqual(result["duration"], media.CLIP_DURATION, places=5)
        self.assertLess(abs(result["audio_duration"] - result["duration"]), .0011)
        self.assertEqual(result["backend"]["resize"], "ffmpeg_cpu" if device == "cpu" else "torch_cuda")
        audio = subprocess.run(["ffmpeg", "-v", "error", "-i", str(destination), "-map", "0:a:0",
                                "-ac", "1", "-ar", "32000", "-f", "f32le", "pipe:1"], capture_output=True, check=True).stdout
        samples = array.array("f")
        samples.frombytes(audio)
        # The source tone occupies t=2..5. The first tone in the cut is at 2-start.
        first_loud = next(i for i, s in enumerate(samples) if abs(s) > .05)
        last_loud = len(samples) - 1 - next(i for i, s in enumerate(reversed(samples)) if abs(s) > .05)
        self.assertAlmostEqual(first_loud / 32000, 2 - start, delta=.003)
        self.assertAlmostEqual(last_loud / 32000, 5 - start, delta=.003)
        self.assertTrue(Path(media.extract_first_frame(destination, self.root / "first.png")).is_file())
        return result

    def test_cpu_keeps_original_audio_position(self):
        self.round_trip("cpu")

    def test_cuda_keeps_original_audio_position(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable in this process")
        self.round_trip("cuda:0")

    def test_source_tracks_must_cover_whole_window(self):
        for start in (0, 2.5):
            with self.subTest(start=start), self.assertRaisesRegex(media.IncompleteClipError, "audio covers"):
                media.transcode_segment(self.source, self.root / "short_audio.mp4",
                                        start=start, end=start + media.CLIP_DURATION,
                                        width=160, height=96, num_frames=124)

    def test_fractional_fps_keeps_last_real_frame_after_seek(self):
        source = self.root / "ntsc.mp4"
        media._run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=160x96:rate=30000/1001:duration=7", "-f", "lavfi", "-i",
                    "sine=sample_rate=32000:duration=7", "-c:v", "libx264", "-threads", "2",
                    "-c:a", "aac", str(source)])
        result = media.transcode_segment(source, self.root / "ntsc-window.mp4", start=18/24, end=142/24,
                                         width=160, height=96, num_frames=124)
        self.assertEqual(result["num_frames"], 124)
        self.assertEqual(result["padded_frames"], 0)
        self.assertAlmostEqual(result["audio_duration"], 124/24, delta=.0011)

    def test_vfr_source_gap_cannot_be_filled_with_duplicate_frames(self):
        source = self.root / "vfr.mkv"
        media._run(["ffmpeg", "-v", "error", "-y", "-i", str(self.source),
                    "-vf", "select='not(between(t,3,3.25))'", "-vsync", "vfr",
                    "-c:v", "libx264", "-threads", "2", "-c:a", "copy", str(source)])
        output = self.root / "preserved.mp4"
        output.write_bytes(b"keep")
        with self.assertRaisesRegex(media.IncompleteClipError, "frame intervals"):
            media.transcode_segment(source, output, start=1.375, end=1.375 + media.CLIP_DURATION,
                                    width=160, height=96, num_frames=124)
        self.assertEqual(output.read_bytes(), b"keep")

    def test_rejects_five_seconds_instead_of_padding_four_frames(self):
        with self.assertRaisesRegex(media.IncompleteClipError, "Window duration"):
            media.transcode_segment(self.source, self.root / "short.mp4", start=1, end=6,
                                    width=160, height=96, num_frames=124)


if __name__ == "__main__":
    unittest.main(verbosity=2)
