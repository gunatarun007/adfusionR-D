import csv
import json
import sys
import time
from pathlib import Path

import cv2 as c
import numpy as n

c.setNumThreads(2)
r = Path("../outputs/v045")
out = r / "review"
out.mkdir(exist_ok=True)

for k in json.loads((r / "sources.json").read_text()):
    if not k.startswith(sys.argv[1]):
        continue
    p = r / k
    for a in range(800):
        if (p / "result.json").exists():
            break
        time.sleep(0.5)
    rec = json.loads((p / "result.json").read_text())
    done = rec["state"] == "done"
    v = c.VideoCapture(str(p / "motion_original.mp4"))
    fps = v.get(5)
    if done:
        b = c.VideoCapture(str(p / "motion_adfusion_output.mp4"))
        t = c.VideoCapture(str(p / "motion_segmentation_preview.mp4"))
        arr = n.load(p / "motion.npz")
        q = arr["quads"]
    imgs = []
    logs = []
    prev = None
    old = None
    start = time.monotonic()
    for i in range(125):
        f = v.read()[1]
        small = c.resize(f, (128, 72), interpolation=3)
        record = {
            "frame": i,
            "source_delta": round(c.absdiff(small, prev).mean(), 3)
            if prev is not None
            else 0,
        }
        prev = small
        if done:
            im = b.read()[1]
            mask = t.read()[1]
            h = c.getPerspectiveTransform(
                q[i], n.float32([[0, 0], [159, 0], [159, 89], [0, 89]])
            )
            tile = c.warpPerspective(im, h, (160, 90))[5:-5, 5:-5]
            record.update(
                rectified_delta=round(c.absdiff(tile, old).mean(), 4)
                if old is not None
                else 0,
                covered=round(float(arr["coverage"][i]), 6),
                step=round(
                    float(n.linalg.norm(q[i] - q[max(i - 1, 0)], axis=1).mean()), 4
                ),
            )
            old = tile
            # Review all pixels on each side of the detected edge.
            x, y, w, ht = c.boundingRect(q[i])
            sl = n.s_[max(0, y - 5) : y + ht + 5, max(0, x - 5) : x + w + 5]
            small = n.hstack(
                [c.resize(a[sl], (90, 54), interpolation=3) for a in (f, im, mask)]
            )
        imgs.append(small)
        time.sleep(max(0, start + (i + 1) / fps - time.monotonic()))
        logs.append(record)
    dur = time.monotonic() - start
    assert not v.read()[0] and (not done or not b.read()[0])
    if done:
        b.release()
        t.release()
    v.release()
    with (out / (k + ".csv")).open("w", newline="") as file:
        w = csv.DictWriter(file, fieldnames=list(logs[0]))
        w.writeheader()
        w.writerows(logs)
    c.imwrite(
        str(out / (k + ".jpg")),
        n.vstack([n.hstack(imgs[i : i + 5]) for i in range(0, 125, 5)]),
    )
    print(k, len(logs), round(dur, 3), max(z["source_delta"] for z in logs), flush=True)
