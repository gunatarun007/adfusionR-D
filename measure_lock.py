"""Score paired screen renders against independent aperture tracks in source pixels."""

import csv
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np


def physical(im, q):
    """Evaluation only. Fit half-height chroma crossings in green source clips."""
    lines = []
    for u, v in zip(q, np.roll(q, -1, axis=0), strict=True):
        t = (v - u) / np.linalg.norm(v - u)
        normal = np.array([-t[1], t[0]])
        xy = u + (v - u) * np.linspace(0.06, 0.94, 150)[:, None]
        pts = xy[:, None] + normal * np.arange(-7, 8)[:, None]
        b, g, red = (
            cv.remap(im, np.float32(pts), None, 1).astype(float).transpose(2, 0, 1)
        )
        signal = g - (b + red) / 2
        half = signal[:, -3:].mean(1) * 0.5
        j = np.argmax(signal > half[:, None], 1)
        k = np.where((half > 18) & (j > 0) & (j < 14))[0]
        i = j[k]
        if len(i) < 60:
            raise ValueError("Insufficient independent chroma samples")
        pos = i - 8 + (half[k] - signal[k, i - 1]) / (signal[k, i] - signal[k, i - 1])
        points = xy[k] + normal * pos[:, None]
        vx, vy, x, y = cv.fitLine(
            np.float32(points[abs(pos - np.median(pos)) < 1.6]),
            cv.DIST_HUBER,
            0,
            0.001,
            0.001,
        ).ravel()
        lines.append([-vy, vx, vy * x - vx * y])
    p = np.cross(np.roll(lines, 1, 0), lines)
    return np.float32(p[:, :2] / p[:, 2:])


def jitter(x):
    return float(np.sqrt(np.mean(np.linalg.norm(np.diff(x, axis=0), axis=2) ** 2)))


def score(folder, truth, static, green):
    q = np.load(folder / "motion.npz")["quads"]
    assert q.shape == truth.shape
    residual = q - truth
    drift = np.linalg.norm(residual[-5:].mean(0) - residual[:5].mean(0), axis=1).mean()
    lag = None
    if not static:
        # Estimate constant fractional delay after removing fixed corner offsets.
        speed = np.gradient(truth.astype(float), axis=0)
        speed -= speed.mean(0)
        lag = float(
            -np.sum(speed * (residual - residual.mean(0)))
            / max(0.001, np.sum(speed**2))
        )
    frames = cv.VideoCapture(str(folder / "motion_adfusion_output.mp4"))
    previous = None
    changes = []
    spill = []
    dest = np.float32([[0, 0], [319, 0], [319, 179], [0, 179]])
    for actual in truth:
        ok, im = frames.read()
        assert ok
        matrix = cv.getPerspectiveTransform(actual, dest)
        tile = cv.warpPerspective(im, matrix, (320, 180))[10:-10, 10:-10]
        if previous is not None:
            changes.append(cv.absdiff(tile, previous).mean())
        previous = tile
        if green:
            mask = cv.polylines(
                np.zeros(im.shape[:2], np.uint8),
                [np.int32(np.rint(actual))],
                True,
                1,
                4,
            )
            b, g, r = im[mask > 0].astype(float).T
            spill.append(int((g - np.maximum(b, r) > 30).sum()))
    assert not frames.read()[0]
    frames.release()
    return {
        "jitter_px": jitter(residual),
        "step_px": jitter(q),
        "drift_px": float(drift),
        "lag_frames": lag,
        "interior_mae": float(np.mean(changes)),
        "green_rim_pixels": float(np.mean(spill)) if green else None,
    }


def compare(old, controls, new, out):
    rows = []
    for k in ["6586294", "5659639", "5571655", "playback", "pan", "zoom"]:
        src = (old if k.isnumeric() else controls) / k
        if (src / "truth.npy").exists():
            truth = np.load(src / "truth.npy")
        else:
            cap = cv.VideoCapture(str(src / "motion_original.mp4"))
            prior = np.load(src / "motion.npz")["quads"]
            seed = np.median(prior, axis=0)
            truth = np.array([physical(cap.read()[1], seed) for _ in prior])
            cap.release()
        static = k in ("5659639", "5571655", "playback")
        for ver, p in [("0.4.2", src), ("0.4.3", new / k)]:
            rows.append(
                {"clip": k, "version": ver, **score(p, truth, static, k.isnumeric())}
            )
    out.mkdir(exist_ok=True, parents=True)
    (out / "metrics.json").write_text(json.dumps(rows, indent=2))
    with (out / "metrics.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:]))
