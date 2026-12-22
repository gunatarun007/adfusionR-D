"""Score saved worker outputs. Run from repo with a path to the benchmark directory."""

import csv
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

doc = Path(__file__).parent
root = Path(sys.argv[1])
manual = json.loads((doc.parent / "v044/manual.json").read_text(encoding="utf-8-sig"))
ann = json.loads((doc / "annotations.json").read_text())
for k in ["R01", "R11"]:
    manual["xy"][k] = ann[k]
frames = manual["frames"]


def edge_offsets(img, ref, quad):
    """Measure local aperture contrast along normals independently from tracker pixels."""
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    offsets = []
    for j in range(4):
        a, b = ref[j], ref[(j + 1) % 4]
        line = b - a
        normal = np.array([-line[1], line[0]]) / np.linalg.norm(line)
        points = a + np.linspace(0.18, 0.82, 25)[:, None] * line
        t = np.arange(-6.0, 6.1, 0.25)
        grid = points[:, None, :] + t[:, None] * normal
        vals = cv.remap(gray, grid.astype("f"), None, cv.INTER_LINEAR).astype(float)
        contrast = np.median(vals[:, 6:] - vals[:, :-6], axis=0)
        peak = contrast.argmax()
        if contrast[peak] < 18 or peak in (0, len(contrast) - 1):
            offsets.append(np.nan)
            continue
        weights = np.maximum(contrast - 0.5 * contrast[peak], 0)
        weights[np.abs(np.arange(len(weights)) - peak) > 5] = 0
        mid = (quad[j] + quad[(j + 1) % 4]) / 2
        offsets.append((mid - a) @ normal - np.average(t[3:-3], weights=weights))
    return offsets


def measure(k, p, series):
    track = np.load(p / "motion.npz")["quads"]
    truth = np.float32(manual["xy"][k]).reshape(-1, 4, 2)
    corners = track[frames]
    residual = corners - truth
    errs = np.linalg.norm(residual, axis=2)
    iou = []
    for x, y in zip(truth, corners):
        common = cv.intersectConvexConvex(x, y)[0]
        iou.append(common / (cv.contourArea(x) + cv.contourArea(y) - common))
    v = cv.VideoCapture(str(p / "motion_original.mp4"))
    offsets = []
    for i, quad in enumerate(track):
        j = min(i // 31, 3)
        ref = truth[j] + (truth[j + 1] - truth[j]) * ((i - frames[j]) / 31)
        offsets.append(edge_offsets(v.read()[1], ref, quad))
    v.release()
    delta = np.diff(offsets, axis=0)
    for row, line in zip(series, offsets):
        row.update(
            {
                name: round(val, 4) if np.isfinite(val) else None
                for name, val in zip(("top", "right", "bottom", "left"), line)
            }
        )
    return {
        "corner_mean_px": errs.mean(),
        "corner_max_px": errs.max(),
        "mean_iou": np.mean(iou),
        "drift_px": np.linalg.norm(residual[-1] - residual[0], axis=1).mean(),
        "edge_step_rms_px": np.sqrt(np.nanmean(delta**2)),
        "valid_edge_steps": np.isfinite(delta).sum(),
        "rectified_mae": np.mean([float(x["rectified_delta"]) for x in series[1:]]),
        "peak_mask_pct": max(float(x["covered"]) for x in series) * 100,
    }


rows = []
timeline = []
review = json.loads((doc / "decisions.json").read_text())
for k, x in json.loads((root / "sources.json").read_text()).items():
    p = root / k
    rec = json.loads((p / "result.json").read_text())
    ok = rec["state"] == "done"
    records = list(csv.DictReader((root / "review" / (k + ".csv")).open()))
    assert len(records) == 125
    vals = measure(k, p, records) if ok else {}
    if (
        k == "R13"
        and (root / "audit" / k / "motion.npz").exists()
        and "step" in records[0]
    ):
        audit = measure(k, root / "audit" / k, records)
        (doc / "vetoed.json").write_text(
            json.dumps({key: float(v) for key, v in audit.items()}, indent=2)
        )
    timeline.extend(
        dict(id=k, vetoed_preview=k == "R13" and "step" in records[0], **row)
        for row in records
    )
    candidate, selected, verdict = review[k]
    disc = json.loads((p / "discovery.json").read_text())
    attempt = p / "attempt1.json"
    rows.append(
        dict(
            id=k,
            eligible=x["eligible"],
            creator=x.get("creator"),
            mode=x["mode"],
            proposal_count=len(disc["samples"]),
            candidate=candidate,
            selected=selected,
            reference=disc["reference"] if selected else None,
            state=rec["state"],
            verdict=verdict,
            reason=rec.get("reason"),
            rss_mb=rec["rss_mb"],
            elapsed_s=rec["elapsed"],
            infrastructure_retry_s=json.loads(attempt.read_text())["elapsed"]
            if attempt.exists()
            else None,
            worker_fps=round(rec["fps"], 3) if ok else None,
            **{name: round(float(v), 4) for name, v in vals.items()},
        )
    )
    if ok:
        print(k, *list(rows[-1].values())[-9:])
for name, data in [("metrics", rows), ("timeline", timeline)]:
    with (doc / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(key for row in data for key in row))
        )
        w.writeheader()
        w.writerows(data)
(doc / "metrics.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
for group in ["R", "H"]:
    subset = [r for r in rows if r["id"][0] == group]
    done = [r for r in subset if r["state"] == "done"]
    print(
        group,
        len(subset),
        sum(r["candidate"] for r in subset),
        sum(r["selected"] for r in subset),
        len(done),
        sum(r["elapsed_s"] for r in subset),
        max(r["rss_mb"] for r in subset),
        len(done) * 125 / sum(r["elapsed_s"] for r in done) if done else None,
    )
