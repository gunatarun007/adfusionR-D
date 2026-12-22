"""Compare paired Playground run directories, without packaging source footage."""

import csv
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from adfusion.temporal import Print


def read(path):
    return json.loads(path.read_text())


def evaluate(old, new):
    baseline = np.load(old / "motion.npz")
    current = np.load(new / "motion.npz")
    q = current["quads"]
    assert len(q) == len(baseline["quads"])
    meta = read(new / "creative.json")
    before, after = [read(p / "metrics.json") for p in (old, new)]
    art = cv.imread(str(new / "adapted.png"))
    texture = Print(art, q, fitted=True)
    height, width = texture.rgb.shape[:2]
    cover = []
    for quad in q:
        x, y, w, h = cv.boundingRect(quad)
        target = quad - np.float32([x - 2, y - 2])
        matrix = cv.getPerspectiveTransform(texture.rect, target * 2 + 0.5)
        alpha = cv.warpPerspective(
            np.ones((height, width), np.float32), matrix, ((w + 4) * 2, (h + 4) * 2)
        )
        cover.append(float(alpha.sum()) / (4 * cv.contourArea(quad)))
    # Layout errors relative to the estimated physical ratio. Actual wall
    # dimensions cannot be measured from these uncalibrated videos.
    old_ratio = np.linalg.norm(q[0, 1] - q[0, 0]) / np.linalg.norm(q[0, 3] - q[0, 0])
    errors = []
    for block in meta["blocks"]:
        sw, sh = block["source_px"]
        _, _, dw, dh = block["rect"]
        errors.append(
            abs((dw / dh) / (sw / sh) * meta["ratio"] * art.shape[0] / art.shape[1] - 1)
        )
    return {
        "id": new.name,
        "frames": len(q),
        "ratio": round(meta["estimated"], 5),
        "confidence": meta["confidence"],
        "old_ratio_proxy": round(float(old_ratio), 5),
        "old_aspect_error_pct": round(
            100 * abs(meta["ratio"] / float(old_ratio) - 1), 4
        ),
        "new_max_aspect_error_pct": round(100 * max(errors), 4),
        "mean_alpha_area_pct": round(100 * float(np.mean(cover)), 4),
        "content_crop_pct": 100 * meta["content_crop"],
        "old_rectified_mae": round(before["rectified_mae"], 5),
        "new_rectified_mae": round(after["rectified_mae"], 5),
        "max_corner_change_px": float(abs(q - baseline["quads"]).max()),
        "old_mean_occlusion": before["mean_occlusion"],
        "new_mean_occlusion": after["mean_occlusion"],
        "adaptation_ms": meta["adapt_ms"],
        "worker_seconds": round(read(new / "result.json")["seconds"], 3),
    }


if __name__ == "__main__":
    old, new, out = map(Path, sys.argv[1:4])
    rows = [evaluate(old / k, new / k) for k in sys.argv[4:]]
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(rows, indent=2))
    with (out / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
