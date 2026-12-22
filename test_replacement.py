import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from adfusion.opportunities import panels, polygon
from adfusion.replacement import register


class ReplacementTests(unittest.TestCase):
    @patch("adfusion.replacement.devices", return_value=[])
    def test_ordinary_content(self, _):
        q = np.float32([[55, 44], [277, 51], [268, 178], [64, 185]])
        mask = polygon((240, 320), q)
        label = mask * 89
        for color in [(55, 50, 53), (225, 160, 113), (112, 106, 100)]:
            f = np.zeros((240, 320, 3), np.uint8)
            f[mask > 0] = color
            cv.putText(f, "16:20", (90, 118), 0, 1, (230, 230, 230), 2)
            best = max(panels(f, label, "screen"), key=lambda c: c.score)
            self.assertLess(np.max(abs(best.q - q)), 4)
            self.assertFalse(list(panels(f, label, "replace")))

    def test_changing_picture_static_camera(self):
        rng = np.random.default_rng(35)
        q = np.float32([[70, 60], [255, 60], [255, 175], [70, 175]])
        ref = rng.integers(0, 120, (240, 320, 3), dtype=np.uint8)
        cv.rectangle(ref, (60, 50), (265, 185), (0, 0, 0), -1)
        ref[60:176, 70:256] = 175
        other = ref.copy()
        other[60:176, 70:256] = rng.integers(80, 255, (116, 186, 3), dtype=np.uint8)
        with patch("adfusion.replacement.cv.VideoCapture") as cap:
            cap.return_value.read.side_effect = [(True, ref), (True, other)]
            _, _, qs = register("test", q, ref, 2, lambda *args: None, polygon)
            np.testing.assert_allclose(qs[1], q, atol=0.6)

    def test_no_exterior_support(self):
        q = np.float32([[70, 60], [255, 60], [255, 175], [70, 175]])
        with self.assertRaisesRegex(ValueError, "fixed features"):
            register("unused", q, np.zeros((240, 320, 3), np.uint8), 1, print, polygon)
