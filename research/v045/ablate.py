"""Run with the unmodified frozen engine, using saved R-series worker outputs."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0, ".")
from adfusion.human import Hybrid
from adfusion.opportunities import SCREEN, SIGN, panels, polygon, segment
from adfusion.replacement import side_samples
from adfusion.surface_lock import aperture, landmarks, locate

cv.setNumThreads(3)
root = Path("../outputs/v044")
model = Hybrid(next(Path("../outputs/v032/model").glob("*human*.onnx")))
for num in [1, 2, 4, 11, 13, 15, 16, 17, 18, 19, 20]:
    k = f"R{num:02}"
    p = root / k
    cap = cv.VideoCapture(str(p / "motion_original.mp4"))
    q = json.loads((p / "surface.json").read_text())["selected"]
    mode = "screen" if num < 15 else "replace"
    for i in sorted(
        set([0, 31, 62, 93, 124] + {1: [2], 4: [82], 13: [83], 19: [3]}.get(num, []))
    ):
        cap.set(1, i)
        im = cap.read()[1]
        g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        if not i:
            ref = im
            gray = g
        label = cv.resize(segment([im])[0, 1], im.shape[1::-1], interpolation=0).astype(
            "uint8"
        )
        found = sorted(panels(im, label, mode), key=lambda x: -x.score)
        row = {
            "id": k,
            "i": i,
            "count": len(found),
            "semantic": round(np.isin(label, SCREEN if num < 15 else SIGN).mean(), 4),
        }
        if num >= 15:
            row["geometry_only"] = len(
                list(panels(im, np.full_like(label, SIGN[0]), mode))
            )
        if q:
            key = (gray, np.float32(q), landmarks(gray, np.float32(q)))
            loc = locate(key, g)
            row["anchors"] = loc is not None
            row["rim"] = bool(loc and aperture(g, loc[0])[0] is not None)
            if num in [1, 2, 11]:
                row["channels"] = [
                    round(aperture(ch, loc[0] if loc else key[1])[1], 2)
                    for ch in cv.split(im)
                ]
            if num in [4, 11, 13]:
                data = np.load(p / "motion.npz")
                t = data["quads"][i]
                base = cv.warpPerspective(ref, data["matrices"][i], g.shape[::-1])
                diff = cv.absdiff(
                    cv.GaussianBlur(base, (5, 5), 1), cv.GaussianBlur(im, (5, 5), 1)
                ).max(2)
                mask = polygon(g.shape, t)
                (x, y), prob = model.detect(im, t)
                people = np.zeros_like(g, dtype="f")
                people[y : y + len(prob), x : x + prob.shape[1]] = prob
                row["raw_person"] = round(
                    float(((people > 0.4) * mask).sum() / mask.sum()), 4
                )
                row["change"] = round(float(((diff > 32) * mask).sum() / mask.sum()), 4)
                row["combined"] = round(float(data["coverage"][i]), 4)
                pts = side_samples(t, np.array([-2, 2]))
                z = cv.remap(g, pts.reshape(320, 2, 2), None, 1).astype(float)
                row["rim_fraction"] = np.round(
                    ((z[:, 1] - z[:, 0] > 16).reshape(4, 80)).mean(1), 2
                ).tolist()
        print(json.dumps(row), flush=True)
    cap.release()
