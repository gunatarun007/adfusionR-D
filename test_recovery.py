import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from adfusion import recovery as r
from adfusion.opportunities import polygon


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.q = np.float32([[20, 20], [180, 20], [180, 110], [20, 110]])
        self.mask = polygon((140, 200), self.q)

    def test_playback_and_physical_crossing(self):
        people = self.mask.astype("f")
        self.assertFalse(r.screen_mask(people, self.mask).any())
        people[:] = 0
        people[30:90, 140:] = 0.92
        self.assertEqual(r.screen_mask(people, self.mask)[55, 170], 1)
        self.assertFalse(r.screen_mask(people * 0, self.mask).any())

    def test_notched_perimeter(self):
        im = cv.cvtColor(self.mask * 200, cv.COLOR_GRAY2BGR)
        self.assertEqual(r.rim(im, self.q, True, True), (1.0, 1.0))
        im[45:85, 170:] = 0
        self.assertEqual(r.rim(im, self.q, True, True)[1], 0.0)

    def test_relative_colour_edges(self):
        im = np.full((140, 200, 3), 30, np.uint8)
        im[self.mask > 0] = [240, 5, 0]
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        self.assertIsNone(r.aperture(gray, self.q)[0])
        fitted, score = r.refine(im, gray, self.q, True)
        self.assertGreater(score, 0.9)
        np.testing.assert_allclose(fitted, self.q, atol=1)

    def test_reverse_blocks_then_forward(self):
        class Reader:
            def set(self, _, i):
                self.pos = i

            def read(self):
                self.pos += 1
                return True, self.pos - 1

            def release(self):
                pass

        with patch.object(cv, "VideoCapture", return_value=Reader()):
            result = list(r.sequence("unused", 45, 35))
        self.assertEqual(result, [(i, i) for i in [*range(35, -1, -1), *range(36, 45)]])

    def test_shape_guard(self):
        seq = np.array([self.q * (1 + i * 0.015) + i for i in range(24)])
        r.verify_shape(seq)
        seq[12, 1, 0] -= 36
        with self.assertRaisesRegex(ValueError, "frame 12"):
            r.verify_shape(seq)
