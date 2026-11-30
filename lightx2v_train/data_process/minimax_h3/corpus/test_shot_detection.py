import unittest

import numpy as np

from .shot_detection import _is_flash, _score_frames


class ShotDetectionTest(unittest.TestCase):
    def test_reversible_illumination_and_true_cut(self):
        rng = np.random.default_rng(4)
        a, b = rng.integers(30, 160, (2, 27, 48, 3), dtype=np.uint8)
        times = np.arange(100) / 30
        flash = [(t, a + 50 if 48 <= i < 50 else a) for i, t in enumerate(times)]
        cut = [(t, b if i >= 50 else frame) for i, (t, frame) in enumerate(flash)]
        self.assertTrue(_is_flash(flash, times[50]))
        self.assertFalse(_is_flash(cut, times[50]))
        no_pulse = [(t, a) for t in times]
        self.assertFalse(_is_flash(no_pulse, times[50]))

    def test_streaming_windows_keep_all_native_frames_and_timestamps(self):
        import torch

        class PixelScore:
            device = "cpu"

            def __call__(self, frames):
                return frames[:, :, 0, 0, :1].float() / 100, None

        for n in (1, 49, 50, 51, 75, 100, 101, 149):
            # Irregular native timestamps ensure time is carried with frames.
            times = np.arange(n) ** 1.1 / 35
            frames = ((t, np.full((27, 48, 3), i, dtype=np.uint8)) for i, t in enumerate(times))
            scored = [(t, p) for t, p, _ in _score_frames(frames, PixelScore())]
            np.testing.assert_equal([t for t, _ in scored], times)
            np.testing.assert_allclose([p for _, p in scored], torch.sigmoid(torch.arange(n) / 100).numpy(), atol=1e-7)
