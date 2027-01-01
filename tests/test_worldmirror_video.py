import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from lightx2v.models.networks.worldmirror.utils.video_utils import _merge_search_windows, _read_window_frames


class TestWorldMirrorVideo(unittest.TestCase):
    def test_window_indices_match_frame_pixels(self):
        with tempfile.TemporaryDirectory() as directory:
            for i in range(61):
                self.assertTrue(cv2.imwrite(str(Path(directory) / f"{i:03d}.png"), np.full((8, 8, 3), i, np.uint8)))

            # The first window ends at 3. The next starts 49 or 50 frames ahead of position 4.
            for target in (56, 57):
                with self.subTest(target=target):
                    cap = cv2.VideoCapture(str(Path(directory) / "%03d.png"), cv2.CAP_IMAGES)
                    self.addCleanup(cap.release)
                    self.assertTrue(cap.isOpened())
                    windows = _merge_search_windows([0, target])
                    frames = _read_window_frames(cap, windows, 61)
                    expected = [*range(4), *range(target - 3, target + 4)]
                    self.assertEqual([(idx, int(frame[0, 0, 0])) for _, idx, frame in frames], [(i, i) for i in expected])
