import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from adfusion import surface_lock as lock


class SurfaceLockTests(unittest.TestCase):
    def setUp(self):
        self.q = np.float32([[50, 40], [260, 40], [260, 175], [50, 175]])
        self.frame = np.random.default_rng(4).integers(
            10, 100, (230, 320, 3), dtype=np.uint8
        )
        cv.rectangle(self.frame, (43, 33), (267, 182), (8, 8, 8), -1)
        cv.rectangle(self.frame, (50, 40), (260, 175), (180, 185, 200), -1)

    def test_static(self):
        q = self.q + np.random.default_rng(3).uniform(-0.10, 0.10, (50, 4, 2))
        result, locked = lock.stabilize(q, q, np.ones(50))
        self.assertTrue(locked)
        self.assertEqual(np.ptp(result, axis=0).max(), 0)

    def test_slow_subpixel_pan(self):
        q = self.q + np.linspace(0, 0.6, 51)[:, None, None]
        result, locked = lock.stabilize(q, q, np.ones(51))
        self.assertFalse(locked)
        np.testing.assert_allclose(result, q, atol=0.0001)

    def test_pan_and_zoom_no_phase_shift(self):
        for step in (0.025, 0.4, 4):
            i = np.arange(50)[:, None, None]
            q = self.q * (1 + 0.001 * i) + i * step
            result, locked = lock.stabilize(q, q, np.ones(50))
            self.assertFalse(locked)
            np.testing.assert_allclose(result, q, atol=0.0001)

    def test_weak_edge_rejected(self):
        fit, score = lock.aperture(np.full(self.frame.shape[:2], 125, np.uint8), self.q)
        self.assertIsNone(fit)
        self.assertEqual(score, 0)

    def test_recovery_after_reference_loss(self):
        original = lock.locate
        with (
            patch.object(cv, "VideoCapture") as cap,
            patch.object(lock, "locate", wraps=lock.locate) as locate,
        ):
            cap.return_value.read.return_value = (True, self.frame)

            def intermittent(key, frame):
                if locate.call_count == 2:
                    return None
                return original(key, frame)

            locate.side_effect = intermittent
            _, _, q, stats = lock.track_screen(
                "test", self.q, self.frame, 4, lambda *args: None
            )
            self.assertEqual(stats["recoveries"], [1])
            self.assertTrue(stats["locked"])
            self.assertEqual(np.ptp(q, axis=0).max(), 0)

    def test_no_support(self):
        with patch.object(cv, "VideoCapture") as cap:
            cap.return_value.read.return_value = (True, np.zeros_like(self.frame))
            with self.assertRaisesRegex(ValueError, "Lost independent"):
                lock.track_screen("test", self.q, self.frame, 2, lambda *args: None)

    def test_no_artwork_outside_aperture(self):
        alpha = np.zeros(self.frame.shape[:2], np.float32)
        cv.fillConvexPoly(alpha, np.int32(self.q), 1.0)
        patch = np.full_like(self.frame, 20)
        rgb = np.full(self.frame.shape, 200, np.float32) * alpha[:, :, None]
        layer = lock.composite_screen(
            patch, self.q, rgb, alpha, lambda im: cv.GaussianBlur(im, (3, 3), 0.52)
        )
        np.testing.assert_allclose(layer[alpha == 0], 20)
        np.testing.assert_allclose(layer[alpha == 1], 200, atol=0.001)
