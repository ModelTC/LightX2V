import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from lightx2v.utils.streaming_video import StreamingVideoWriter


class StreamingVideoWriterTest(unittest.TestCase):
    def test_fractional_rate_without_round(self):
        class Rate(Fraction):
            __round__ = None

        with tempfile.TemporaryDirectory() as directory, patch("lightx2v.utils.streaming_video.subprocess.Popen") as popen:
            popen.return_value.wait.return_value = 0
            writer = StreamingVideoWriter(Path(directory) / "video.mp4", Rate(30000, 1001))
            writer.start(48, 64)
            with writer.finish():
                pass
            popen.assert_called_once()
            args = popen.call_args.args[0]
            self.assertEqual(args[args.index("-framerate") + 1], "30000/1001")
            for option in ("-g", "-keyint_min"):
                self.assertEqual(args[args.index(option) + 1], "30")

    def test_encoder_setup_error_reaches_finish(self):
        class BadRate(float):
            def __str__(self):
                raise ValueError("invalid rate string")

        with tempfile.TemporaryDirectory() as directory:
            writer = StreamingVideoWriter(Path(directory) / "video.mp4", BadRate(24))
            writer.start(48, 64)
            with self.assertRaisesRegex(RuntimeError, "Streaming video encoding failed") as exc:
                writer.close()
            self.assertIsInstance(exc.exception.__cause__, ValueError)
            self.assertEqual(str(exc.exception.__cause__), "invalid rate string")
            writer._thread.join(timeout=5)
            self.assertFalse(writer._thread.is_alive())
            self.assertFalse(list(Path(directory).iterdir()))
