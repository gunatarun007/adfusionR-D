import unittest

import cv2 as cv
import numpy as np

from adfusion.plane_track import align, neighborhood, points, seamless
from adfusion.recovery import corroborated


class SemanticRecovery(unittest.TestCase):
    def test_local_component_and_inverse_depth(self):
        label = np.ones((100, 100))
        label[10:90, 10:50] = 0
        label[10:20, 80:90] = 0
        z = np.ones((2, 100, 100))
        z[:, :, 30:33] = 4  # sparse outlier, below the 10% trim
        wall, zone = neighborhood((np.ones_like(label), label), (100, 100), z)
        self.assertEqual(wall.sum(), 3200)
        self.assertFalse(zone[40, 32])
        self.assertTrue(zone[40, 53])
        self.assertFalse(zone[15, 85])
        with self.assertRaises(ValueError):
            neighborhood((np.zeros_like(label), label), (100, 100))

    def test_shallow_return(self):
        frame = np.full((400, 400, 3), 190, np.uint8)
        frame[:, 215:224] = 168
        keep = seamless(frame, np.ones((400, 400), np.uint8))
        self.assertFalse(keep[200, 220])
        self.assertTrue(keep[200, 160])

    def test_foreground_exclusion_and_motion(self):
        f = np.random.default_rng(5).integers(0, 255, (320, 480), dtype=np.uint8)
        q = cv.warpAffine(f, np.float32([[1, 0, 4], [0, 1, -2]]), (480, 320))
        mask = np.zeros_like(f)
        key = (f, points(f, 1 - mask), np.eye(3))
        self.assertIsNone(align(key, q, 1 - mask))
        result = align(key, q, mask)
        self.assertIsNotNone(result)
        np.testing.assert_allclose(result[0][:2, 2], [4, -2], atol=0.2)

    def test_missing_detection_cannot_supply_motion_vote(self):
        self.assertFalse(corroborated(None, None, None, [], False))
