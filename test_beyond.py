import unittest
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np

from adfusion import beyond as b
from adfusion import opportunities as o


class BeyondTests(unittest.TestCase):
    def test_order(self):
        q = np.float32([[40, 30], [241, 13], [220, 175], [53, 169]])
        for i in range(4):
            np.testing.assert_allclose(o.order(np.roll(q[::-1], i, axis=0)), q)

    def test_screen(self):
        im = np.zeros((256, 400, 3), np.uint8)
        cv.rectangle(im, (50, 40), (320, 195), (4, 220, 20), -1)
        hits = list(o.panels(im, np.full(im.shape[:2], 89), "screen"))
        self.assertTrue(any(h.green for h in hits))
        self.assertFalse(list(o.panels(im, np.zeros(im.shape[:2]), "replace")))

    def test_unbounded(self):
        im = np.full((240, 320, 3), 120, np.uint8)
        self.assertFalse(list(o.panels(im, np.full(im.shape[:2], 43), "replace")))

    def test_no_table_on_floor(self):
        im = np.zeros((120, 180, 3), np.uint8)
        with patch.object(o, "infer", return_value=(np.ones((2, 120, 180)), {})):
            self.assertFalse(list(o.plane(im, np.full((120, 180), 3), "product", 0.75)))

    def test_auto_fallback(self):
        with (
            patch.object(b, "compose", side_effect=ValueError),
            patch.object(b, "wall") as wall,
        ):
            for mode in ["replace", "screen", "horizontal", "product"]:
                with self.assertRaises(ValueError):
                    b.run(None, None, Path("."), None, "25", print, mode)
            wall.assert_not_called()
            b.run(None, None, Path("."), None, "25", print, "auto")
            wall.assert_called_once()

    def test_carton_depth(self):
        q = np.float32(
            [
                [10, 55],
                [50, 55],
                [60, 65],
                [20, 65],
                [10, 5],
                [50, 5],
                [60, 15],
                [20, 15],
            ]
        )
        im = np.full((85, 80, 3), 130, np.uint8)
        rgb, a = b.carton(im, q, np.full((25, 25, 3), 200, np.uint8), 1)
        self.assertGreater(a.sum(), 40 * 50)
        self.assertLess(rgb[68, 40, 0], 130)
