"""Conservative wall-neighbourhood tracking for shots with changing foreground."""

import json

import cv2 as cv
import numpy as np

from .anchors import flow, people
from .motion_tracking import project


def neighborhood(pred, size, depth=None):
    prob, label = pred
    w, h = size
    wall = cv.resize(np.uint8((label == 0) & (prob > 0.55)), size, interpolation=0)
    _, ids, stats, _ = cv.connectedComponentsWithStats(wall)
    if len(stats) < 2 or stats[1:, 4].max() < 0.07 * w * h:
        raise ValueError("No broad semantic wall for localized tracking")
    wall = np.uint8(ids == 1 + stats[1:, 4].argmax())
    # Window frames, trim and fixtures may have a different semantic class.
    dist = cv.distanceTransform(1 - wall, cv.DIST_L2, 3)
    near = dist < 0.14 * min(size)
    if depth is not None:
        z = depth.mean(0)
        low, high = np.percentile(z[wall > 0], [10, 90])
        spread = np.ptp(np.percentile(z, [5, 95]))
        near &= (z >= low - 0.12 * spread) & (z <= high + 0.12 * spread)
    return wall, np.uint8(near)


def points(gray, zone):
    h, w = gray.shape
    pts = []
    step = max(40, min(h, w) // 9)
    for y in range(0, h, step):
        for x in range(0, w, step):
            sl = np.s_[y : y + step, x : x + step]
            if not zone[sl].any():
                continue
            a = cv.goodFeaturesToTrack(
                gray[sl], 16, 0.01, 6, mask=zone[sl], blockSize=5
            )
            if a is not None:
                pts.extend(a[:, 0] + [x, y])
    return np.float32(pts).reshape(-1, 2)


def align(key, gray, human):
    base, p, H = key
    if len(p) < 16:
        return None
    q, ok = flow(base, gray, p)
    h, w = gray.shape
    x, y = np.clip(np.rint(q).astype(int), 0, [w - 1, h - 1]).T
    ok &= (human[y, x] == 0) & (x > 3) & (y > 3) & (x < w - 4) & (y < h - 4)
    a, b = p[ok], q[ok]
    if len(a) < 16:
        return None
    mat, valid = cv.estimateAffinePartial2D(a, b, ransacReprojThreshold=1.8)
    if mat is None:
        return None
    keep = valid.ravel() > 0
    u, v = a[keep], b[keep]
    if len(u) < 16 or keep.mean() < 0.58:
        return None
    # Hold out spatially interleaved landmarks to validate the two-axis fit.
    test = np.arange(len(u)) % 4 == 0
    chk, _ = cv.estimateAffinePartial2D(u[~test], v[~test], ransacReprojThreshold=1.8)
    if chk is None:
        return None
    err = np.linalg.norm(u[test] @ chk[:, :2].T + chk[:, 2] - v[test], axis=1)
    rms = np.sqrt(np.mean(np.sum((u @ mat[:, :2].T + mat[:, 2] - v) ** 2, axis=1)))
    dist = np.sqrt(np.mean(np.sum((u - u.mean(0)) ** 2, axis=1)))
    if (
        rms > 1.05
        or np.median(err) > 1.2
        or dist < 0.08 * min(w, h)
        or cv.contourArea(cv.convexHull(u)) < 0.006 * w * h
    ):
        return None
    return (
        np.vstack([mat, [0, 0, 1]]) @ H,
        [len(u), float(keep.mean()), float(rms)],
        v,
        float(dist),
    )


def follow(src, size, hybrid, info, progress, out, depth=None):
    _ids, _frames, pred = info
    wall, zone = neighborhood(pred[0], size, depth)
    cap = cv.VideoCapture(str(src))
    n = int(cap.get(7))
    log = []
    support = []
    mats = []
    quality = []
    keys = []
    blurred = 0
    prior = None
    last = np.eye(3)
    probes = np.float32(cv.boxPoints(cv.minAreaRect(cv.findNonZero(wall))))
    try:
        for i in range(n):
            if progress and i % 5 == 0:
                progress("Verifying wall landmarks", i, n)
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Missing wall frame")
            frame = cv.resize(frame, size, interpolation=cv.INTER_AREA)
            gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            person = people(frame, hybrid)
            if i == 0:
                keys = [(0, (gray, points(gray, zone * (1 - person)), last))]
                structure = (
                    cv.dilate(cv.Canny(gray, 50, 120), None, iterations=6)
                    * zone
                    * (1 - person)
                )
            small = cv.resize(gray, (80, 80), interpolation=cv.INTER_AREA)
            cut = prior is not None and cv.absdiff(prior, small).mean() > 45
            prior = small
            best = None
            for idx, key in keys[::-1]:
                fit = align(key, gray, person)
                if fit is None:
                    continue
                M, stats, pts, span = fit
                step = np.max(
                    np.linalg.norm(project(probes, last) - project(probes, M), axis=1)
                )
                if (
                    step > 0.055 * min(size)
                    or not 0.55 < np.linalg.det(M[:2, :2]) < 2.2
                ):
                    continue
                best = (M, stats, pts, idx, span)
                break
            if cut:
                best = None
            if best is None:
                log.append(
                    {
                        "frame": i,
                        "state": "cut" if cut else "unsupported",
                        "people": float(person.mean()),
                        "keys": [int(k) for k, _ in keys],
                    }
                )
                if i >= max(3 * cap.get(5), n / 2):
                    break
                raise ValueError(f"No verified wall structure at frame {i}")
            last, stats, pts, idx, span = best
            region = (cv.warpPerspective(structure, last, size) > 0) & (person == 0)
            focus = (
                float(np.percentile(abs(cv.Laplacian(gray, cv.CV_32F))[region], 90))
                if region.sum() > 500
                else None
            )
            if not i:
                baseline = focus
            blurred = (
                blurred + 1
                if baseline and focus is not None and focus < 0.25 * baseline
                else 0
            )
            if blurred >= max(3, round(0.25 * cap.get(5))):
                end = i - blurred + 1
                if end < max(3 * cap.get(5), n / 2):
                    raise ValueError(f"Wall defocused at frame {end}")
                del mats[end:], support[end:], quality[end:], log[end:]
                log.append({"frame": end, "state": "defocus", "confirmed": i})
                break
            refresh = i - keys[-1][0] >= 12 or (
                idx != keys[-1][0] and i > keys[-1][0] + 1
            )
            if refresh:
                local = cv.warpPerspective(zone, last, size, flags=cv.INTER_NEAREST)
                p = points(gray, local * (1 - person))
                if len(p) >= 20:
                    keys = keys[:1] + keys[1:][-2:] + [(i, (gray, p, last))]
            log.append(
                {
                    "frame": i,
                    "key": idx,
                    "focus": focus,
                    "inliers": stats[0],
                    "ratio": stats[1],
                    "rms": stats[2],
                    "radius": span,
                    "people": float(person.mean()),
                }
            )
            support.append(pts)
            mats.append(last)
            quality.append(stats)
    finally:
        cap.release()
        (out / "wall_track.json").write_text(json.dumps(log))

    return (
        np.array(mats),
        np.array(quality),
        support,
        [
            i
            for i, x in enumerate(log[: len(mats)])
            if x["key"] != 0 and x["key"] != log[i - 1]["key"]
        ],
    )


def seamless(frame, wall):
    """Guard low-contrast vertical or horizontal folds near returns and trim."""
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    unit = max(5, round(min(gray.shape) * 0.065) | 1)
    soft = cv.GaussianBlur(gray, (7, 7), 2)
    safe = wall.copy()
    for shape in ((1, unit), (unit, 1)):
        ridge = cv.morphologyEx(soft, cv.MORPH_BLACKHAT, np.ones(shape, np.uint8))
        persistent = cv.blur(ridge, shape)
        safe[cv.dilate(persistent, None, iterations=unit // 3) > 9] = 0
    return safe > 0
