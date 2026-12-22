"""Independent masks for real crossing and unobstructed playback annotations."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0, ".")
from adfusion.human import Hybrid
from adfusion.opportunities import polygon
from adfusion.recovery import screen_mask
from occlusion_check import score

cv.setNumThreads(3)
root = Path("../outputs/v032")
model = Hybrid(next((root / "model").glob("*human*.onnx")))


def predict(frame, q, region):
    (x, y), prob = model.detect(frame, q)
    people = np.zeros(frame.shape[:2], "f")
    people[y : y + len(prob), x : x + prob.shape[1]] = prob
    # Match the compositor crop exactly.
    a, b = np.maximum(0, np.int32(q.min(0)) - 16)
    u, v = np.int32(q.max(0)) + 17
    sl = np.s_[b:v, a:u]
    keep = np.zeros_like(people)
    keep[sl] = screen_mask(people[sl], polygon(people.shape, q)[sl], frame[sl])
    return people[region], keep[region]


p = root / "K03"
vid = cv.VideoCapture(str(p / "motion_original.mp4"))
truth = []
raw = []
masks = []
for i, q in enumerate(np.load(p / "motion.npz")["quads"]):
    frame = vid.read()[1]
    path = root / "manual" / f"{i}.png"
    if not path.exists():
        continue
    truth.append(cv.imread(str(path), 0)[10:67, 13:55] > 0)
    a, b = predict(frame, q, np.s_[126:183, 741:783])
    raw.append(a)
    masks.append(b)
vid.release()
results = {
    "K03": {
        "frames": len(truth),
        "raw": score(np.array(raw), np.array(truth)),
        "protected": score(np.array(masks), np.array(truth)),
    }
}
manual = json.loads(Path("research/v044/manual.json").read_text())
for k in ("R04", "R13"):
    p = Path("../outputs/v044") / k
    vid = cv.VideoCapture(str(p / "motion_original.mp4"))
    records = []
    for i, xy in zip(manual["frames"], manual["xy"][k]):
        vid.set(1, i)
        frame = vid.read()[1]
        q = np.float32(xy).reshape(4, 2)
        a, b = predict(
            frame,
            q,
            cv.erode(polygon(frame.shape[:2], q), np.ones((5, 5), np.uint8)) > 0,
        )
        records.append(
            {"frame": i, "raw": float(a.mean()), "protected": float(b.mean())}
        )
    results[k] = records

# Right margin of the display, hand read from 4x source frames.
ann = json.loads(
    Path("research/v045/annotations.json").read_text(encoding="utf-8-sig")
)["R13"]
vid = cv.VideoCapture("../outputs/v044/R13/motion_original.mp4")
q = np.float32([[341, 285], [385, 286], [386, 326], [342, 328]])
y, x = np.mgrid[286:327, 343:387]
valid = x <= np.interp(y, ann["y"], ann["right_x"])
truth = []
raw = []
masks = []
for i, boundary in ann["person_x"].items():
    vid.set(1, int(i))
    a, b = predict(vid.read()[1], q, np.s_[286:327, 343:387])
    truth.append((x >= np.interp(y, ann["y"], boundary))[valid])
    raw.append(a[valid])
    masks.append(b[valid])
results["R13_crossing"] = {
    "frames": len(truth),
    "raw": score(np.array(raw), np.array(truth)),
    "protected": score(np.array(masks), np.array(truth)),
}
print(json.dumps(results, indent=2))
