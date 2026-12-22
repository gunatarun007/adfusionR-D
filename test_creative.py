import json
import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

from adfusion.creative import UNIT, choose, estimate, layout, parse_ratio, prepare
from adfusion.temporal import Print


class CreativeTests(unittest.TestCase):
    def test_known_rectangles(self):
        for r in [1, 9 / 16, 16 / 9, 2.39, 3.5, 0.43]:
            for angles in [[0, 0, 0], [0.24, -0.42, 0.04]]:
                points = np.column_stack([(UNIT - 0.5) * [r, 1], np.zeros(4)])
                camera = np.float64([[960, 0, 480], [0, 960, 270], [0, 0, 1]])
                q = cv.projectPoints(
                    points, np.float64(angles), np.float64([0, 0, 4]), camera, None
                )[0].reshape(4, 2)
                meta = estimate(q, (540, 960))
                self.assertAlmostEqual(meta["estimated"] / r, 1, delta=0.001)
                self.assertTrue(0 <= meta["confidence"] <= 1)

    def test_invalid(self):
        for val in ["0:1", "1:0", "-3", "NaN", "inf", "3:4:5", "33", "0.001", ":"]:
            with self.assertRaises(ValueError):
                parse_ratio(val)
        self.assertIsNone(parse_ratio(" "))
        self.assertAlmostEqual(parse_ratio("9:16"), 9 / 16)
        with self.assertRaises(ValueError):
            estimate(np.zeros((4, 2)), (540, 960))

    def test_closest(self):
        images = [np.zeros((100, w, 3), np.uint8) for w in [50, 100, 180, 330]]
        for i, r in enumerate([0.55, 1.1, 1.77, 3.5]):
            self.assertEqual(choose(images, r), i)

    def test_full_image_fits(self):
        image = np.zeros((210, 140, 3), np.uint8)
        image[:, ::10] = (40, 50, 70)
        for r in [1 / 32, 0.5, 1, 1.33, 2.35, 3.6, 32]:
            canvas, info = layout(image, r)
            self.assertEqual(len(info["blocks"]), 1)
            self.assertEqual(info["blocks"][0]["source_px"], [140, 210])
            self.assertLess(info["blocks"][0]["scale_error"], 0.02)
            self.assertLess(abs(canvas.shape[1] - r * canvas.shape[0]), max(1, r))

    def test_separator_and_brand_colors(self):
        image = np.full((400, 300, 3), 245, np.uint8)
        image[30:115, 20:270] = (5, 180, 220)
        image[155:380, 10:290] = (70, 12, 15)
        canvas, info = layout(image, 2)
        self.assertEqual(len(info["blocks"]), 2)
        for b, color in zip(info["blocks"], [(5, 180, 220), (70, 12, 15)], strict=True):
            x, y, w, h = b["rect"]
            np.testing.assert_array_equal(canvas[y + h // 2, x + w // 2], color)
        image[120:155, 110] = 0
        self.assertEqual(len(layout(image, 2)[1]["blocks"]), 1)

    def test_override_and_sampling(self):
        q = UNIT * [180, 120] + 40
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            (out / "formats.json").write_text(json.dumps({"ratio": "9:16", "extra": 1}))
            cv.imwrite(str(out / "format-0.png"), np.full((160, 90, 3), 57, np.uint8))
            canvas = prepare(np.zeros((120, 180, 3), np.uint8), q, (400, 640), out)
            self.assertEqual(
                json.loads((out / "creative.json").read_text())["selected"], 2
            )
            self.assertTrue((canvas == 57).all())
            fixed = Print(canvas, np.array([q]))
            dynamic = Print(canvas, np.array([q]), fitted=True)
            self.assertEqual(fixed.rgb.shape[:2], (240, 360))
            self.assertAlmostEqual(
                dynamic.rgb.shape[1] / dynamic.rgb.shape[0], 9 / 16, delta=0.005
            )
