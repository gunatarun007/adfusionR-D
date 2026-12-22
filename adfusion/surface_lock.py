"""Offline physical display registration, independent of the programme colour."""

import cv2 as cv
import numpy as np

from .motion_tracking import project
from .replacement import side_samples


def aperture(gray, prediction):
    """Localise four subpixel intensity transitions, with robust spatial support."""
    off = np.arange(-5.0, 5.01, 0.5)
    xy = side_samples(prediction, off)
    samples = (
        cv.remap(gray, xy.reshape(320, -1, 2), None, cv.INTER_LINEAR)
        .reshape(4, 80, -1)
        .astype(float)
    )
    grad = np.abs(samples[:, :, 2:] - samples[:, :, :-2])
    axes = off[1:-1]
    # Prefer the nearby coherent inner rim over reflections or programme edges.
    peak = (grad * np.exp(-0.045 * axes**2)).argmax(2)
    weights = grad**2 * (abs(np.arange(len(axes)) - peak[:, :, None]) <= 3)
    positions = (weights @ axes) / np.maximum(1.0, weights.sum(2))
    delta = np.roll(prediction, -1, axis=0) - prediction
    normal = delta[:, ::-1] * [-1, 1] / np.linalg.norm(delta, axis=1)[:, None]
    points = xy[:, :, 10] + positions[:, :, None] * normal[:, None]
    lines = []
    scores = []
    for i, p in enumerate(points):
        valid = grad[i].max(1) > 10
        if valid.sum() < 36:
            return None, 0.0
        for radius in (2.2, 1.05, 0.8):
            vx, vy, x, y = cv.fitLine(
                np.float32(p[valid]), cv.DIST_HUBER, 0, 0.001, 0.001
            ).ravel()
            distance = np.abs((p[:, 0] - x) * vy - (p[:, 1] - y) * vx)
            valid = (distance < radius) & (grad[i].max(1) > 10)
            if valid.sum() < 34 or np.ptp(np.where(valid)[0]) < 48:
                return None, 0.0
        lines.append([-vy, vx, vy * x - vx * y])
        scores.append(valid.mean())
    corners = np.cross(np.roll(lines, 1, axis=0), lines)
    if np.min(abs(corners[:, 2])) < 0.3:
        return None, 0.0
    q = np.float32(corners[:, :2] / corners[:, 2:])
    if not cv.isContourConvex(q) or abs(q - prediction).max() > 5:
        return None, 0.0
    return q, float(min(scores))


def landmarks(gray, q):
    mask = cv.fillConvexPoly(np.zeros_like(gray), np.int32(np.rint(q)), 1)
    distance = cv.distanceTransform(1 - mask, cv.DIST_L2, 3)
    ring = np.uint8((distance > 9) & (distance < max(75, min(gray.shape) * 0.28)))
    return cv.goodFeaturesToTrack(gray, 500, 0.003, 6, mask=ring)


def locate(key, cur):
    gray, q, anchors = key
    if anchors is None or len(anchors) < 6:
        return None
    lk = {"winSize": (15, 15), "maxLevel": 3}
    f, st, err = cv.calcOpticalFlowPyrLK(gray, cur, anchors, None, **lk)
    b, bs, _ = cv.calcOpticalFlowPyrLK(cur, gray, f, None, **lk)
    valid = (
        (st * bs).ravel().astype(bool)
        & (np.linalg.norm(b - anchors, axis=2).ravel() < 1)
        & (err.ravel() < 21)
    )
    a = anchors[valid, 0]
    z = f[valid, 0]
    if len(a) < 6:
        return None
    M, inliers = cv.estimateAffinePartial2D(a, z, ransacReprojThreshold=1.8)
    if M is None or inliers.sum() < 6 or inliers.mean() < 0.42:
        return None
    H = np.vstack([M, [0, 0, 1]])
    keep = inliers.ravel() > 0
    residual = np.linalg.norm(project(a, H) - z, axis=1)
    if len(a) >= 16 and np.median(residual) > 0.35:
        model, g = cv.findHomography(a, z, cv.RANSAC, 1.8)
        if (
            model is not None
            and g.sum() >= keep.sum()
            and cv.contourArea(cv.convexHull(a[g.ravel() > 0]))
            > 0.5 * cv.contourArea(q)
        ):
            r = np.linalg.norm(project(a, model) - z, axis=1)
            if (
                np.median(r) < 0.72 * np.median(residual)
                and np.max(abs(project(q, model) - project(q, H)))
                < 0.035 * gray.shape[1]
            ):
                H, residual, keep = model, r, g.ravel() > 0
    pred = project(q, H)
    if not cv.isContourConvex(pred) or cv.contourArea(pred) < 0.3 * cv.contourArea(q):
        return None
    return pred, [keep.sum(), keep.mean(), np.sqrt(np.mean(residual[keep] ** 2))]


def stabilize(measured, predicted, confidence):
    """Symmetric, motion-adaptive filter. Never integrate framewise deltas."""
    med = np.median(measured, axis=0)
    # A sustained subpixel pan can still sit inside the noise envelope.
    groups = np.array_split(measured, min(5, len(measured)))
    centers = np.array([np.median(group.mean(axis=1), axis=0) for group in groups])
    steady = (
        np.ptp(centers, axis=0).max() < 0.18
        and np.max(abs(measured - med)) < 0.42
        and np.percentile(abs(predicted - np.median(predicted, axis=0)), 95) < 0.45
    )
    if steady:
        return np.broadcast_to(med, measured.shape).copy(), True
    out = measured.copy()
    for i in range(1, len(measured) - 1):
        radius = min(3, i, len(measured) - 1 - i)
        idx = np.arange(-radius, radius + 1)
        offsets = measured[i + idx] - measured[i]
        speed = np.max(np.linalg.norm(measured[i + 1] - measured[i - 1], axis=1)) / 2
        acceleration = np.max(
            np.linalg.norm(offsets[radius - 1] + offsets[radius + 1], axis=1)
        )
        # Reduce the correction for coherent fast movement and direction changes.
        weight = np.exp(-0.5 * (idx / 1.05) ** 2) * confidence[i + idx]
        correction = np.average(offsets, axis=0, weights=weight)
        gain = 1 / (1 + (speed / 3) ** 2 + (acceleration / 0.65) ** 2)
        out[i] += np.clip(correction, -0.32, 0.32) * gain
    return out, False


def track_screen(src, q, ref, n, progress):
    gray = cv.cvtColor(ref, cv.COLOR_BGR2GRAY)
    initial, score = aperture(gray, q)
    if initial is None:
        initial = q
    root = (gray, initial, landmarks(gray, initial))
    if root[2] is None or len(root[2]) < 6:
        raise ValueError("Too few fixed features outside the panel")
    key = None
    measured = []
    predicted = []
    quality = []
    confidence = []
    recovered = []
    cap = cv.VideoCapture(str(src))
    try:
        for i in range(n):
            if i % 4 == 0:
                progress("Locking the physical display", i, n)
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Incomplete display track")
            cur = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            for recovery, base in enumerate((root, key)):
                if base is None:
                    continue
                located = locate(base, cur)
                if located is None:
                    continue
                pred, stats = located
                fitted, score = aperture(cur, pred)
                if fitted is None:
                    continue
                if recovery and (score < 0.72 or stats[1] < 0.65 or stats[2] > 0.85):
                    continue
                if np.any(fitted < 1) or np.any(
                    fitted >= np.array(cur.shape[::-1]) - 1
                ):
                    continue
                if recovery:
                    recovered.append(i)
                elif (
                    score > 0.78
                    and stats[1] > 0.7
                    and stats[2] < 0.65
                    and (key is None or i % 10 == 0)
                ):
                    # Only root-verified frames may become recovery references.
                    key = (cur, fitted, landmarks(cur, fitted))
                measured.append(fitted)
                predicted.append(pred)
                quality.append(stats)
                confidence.append(score * stats[1])
                break
            else:
                raise ValueError(
                    f"Lost independent bezel and anchor support at frame {i}"
                )
    finally:
        cap.release()
    qs, locked = stabilize(
        np.float32(measured), np.float32(predicted), np.array(confidence)
    )
    H = np.array([cv.getPerspectiveTransform(qs[0], quad) for quad in qs])
    diagnostics = {
        "locked": bool(locked),
        "recoveries": recovered,
        "confidence": round(float(np.median(confidence)), 3),
    }
    return H, np.array(quality), qs, diagnostics


def composite_screen(patch, local, rgb, alpha, expose):
    """Keep the geometric matte separate from the texture reconstruction filter."""
    # Subpixel coverage is already present in the 2x rasterization. Blurring
    # premultiplied pixels across the edge exposes the original programme.
    straight = rgb / np.maximum(0.001, alpha[:, :, None])
    soft = expose(rgb) / np.maximum(0.001, expose(alpha)[:, :, None])
    ink = np.where((alpha < 0.99)[:, :, None], straight, soft)
    under = patch.astype("float32")
    # Restore the bezel contribution in mixed pixels using the outer side
    # of a locally uniform trim. Never expand the creative beyond its matte.
    boundary = (alpha < 1) & (cv.dilate(alpha, np.ones((3, 3), np.uint8)) > 0)
    y, x = np.where(boundary)
    if len(x):
        pts = np.column_stack((x, y)).astype("float32")
        edges = np.roll(local, -1, axis=0) - local
        inward = edges[:, ::-1] * [-1, 1] / np.linalg.norm(edges, axis=1)[:, None]
        distances = ((pts[:, None] - local) * inward).sum(2)
        idx = distances.argmin(1)
        normal = inward[idx]

        def sample(amount):
            coords = np.float32(pts - amount * normal).reshape(-1, 1, 2)
            return cv.remap(
                patch, coords, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
            )[:, 0].astype("float32")

        outer = sample(2)
        farther = sample(3)
        inner = sample(-3)
        drift = inner - outer
        mix = ((under[y, x] - outer) * drift).sum(1) / np.maximum((drift**2).sum(1), 1)
        stable = (
            (abs(outer - farther).max(1) < 24)
            & (mix > 0.025)
            & (mix < 1.1)
            & (abs(drift).max(1) > 40)
        )
        # Remove only contamination aligned with the interior colour.
        cleaned = under[y, x] - np.clip(mix, 0, 1)[:, None] * drift
        under[y[stable], x[stable]] = cleaned[stable]
    return ink * alpha[:, :, None] + under * (1 - alpha[:, :, None])
