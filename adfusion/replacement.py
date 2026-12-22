"""Reference proposals and peripheral feature registration for physical panels."""

import hashlib
from pathlib import Path

import cv2 as cv
import numpy as np

from .motion_tracking import project


def devices(frame):
    """Decode COCO television/laptop boxes. Boxes only supply context."""
    model = Path(__file__).resolve().parents[1] / "models/nanodet.onnx"
    if not model.exists():
        return []
    if (
        hashlib.sha256(model.read_bytes()).hexdigest()
        != "4b82da9944b88577175ee23a459dce2e26e6e4be573def65b1055dc2d9720186"
    ):
        raise ValueError("Unexpected NanoDet weights")
    net = cv.dnn.readNet(str(model))
    x = (cv.resize(frame, (416, 416)) - [103.53, 116.28, 123.675]) / [
        57.375,
        57.12,
        58.395,
    ]
    net.setInput(x.transpose(2, 0, 1)[None].astype("float32"))
    heads = net.forward(net.getUnconnectedOutLayersNames())
    boxes = []
    for scores, dist in zip(heads[::2], heads[1::2]):
        width = round(np.sqrt(scores.shape[1]))
        step = 416 / width
        for i in np.flatnonzero(scores[0, :, 62:64].max(1) > 0.27):
            z = dist[0, i].reshape(4, 8)
            prob = np.exp(z - z.max(1, keepdims=True))
            d = (prob @ np.arange(8)) / prob.sum(1) * step
            xy = (np.array([i % width, i // width]) + 0.5) * step - 0.5
            bounds = np.array([xy - d[:2], xy + d[2:]]) * frame.shape[1::-1] / 416
            boxes.append((bounds, float(scores[0, i, 62:64].max())))
    return sorted(boxes, key=lambda t: -t[1])[:16]


def side_samples(q, offsets):
    delta = np.roll(q, -1, axis=0) - q
    normal = delta[:, ::-1] * [-1, 1] / np.linalg.norm(delta, axis=1)[:, None]
    line = q[:, None] + delta[:, None] * np.linspace(0.055, 0.945, 80)[None, :, None]
    return np.float32(line[:, :, None] + normal[:, None, None] * offsets[:, None])


def edge_fit(q, edges, radius):
    # Fit four independent lines to nearest Canny hits. Avoid interior texture.
    offsets = np.arange(-radius, radius + 1)
    pts = side_samples(q, offsets)
    hits = (
        cv.remap(edges, pts.reshape(320, -1, 2), None, cv.INTER_NEAREST).reshape(
            4, 80, -1
        )
        > 0
    )
    lines = []
    for points, hit in zip(pts, hits):
        i = np.where(hit.any(1))[0]
        if len(i) < 38:
            return None
        best = np.argmin(np.where(hit[i], abs(offsets), 999), 1)
        xy = points[i, best]
        vx, vy, x, y = cv.fitLine(xy, cv.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append([-vy, vx, vy * x - vx * y])
    corners = np.cross(np.roll(lines, 1, axis=0), lines)
    if np.min(abs(corners[:, 2])) < 0.32:
        return None
    fitted = np.float32(corners[:, :2] / corners[:, 2:])
    if np.max(abs(fitted - q)) > radius * 2:
        return None
    return fitted


def frames(gray):
    """Find four long segments whose extensions meet near actual endpoints."""
    lines = cv.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return
    pts = lines.reshape(-1, 2, 2)
    vec = pts[:, 1] - pts[:, 0]
    length = np.linalg.norm(vec, axis=1)
    ids = np.argsort(-length)[:150]
    ids = ids[length[ids] > max(24, 0.055 * min(gray.shape))]
    pts, vec, length = pts[ids], vec[ids], length[ids]
    flat = np.abs(vec[:, 0]) > np.abs(vec[:, 1])
    horizontal = np.where(flat)[0]
    vertical = np.where(~flat)[0]
    if not len(vertical):
        return
    hom = np.concatenate([pts, np.ones((*pts.shape[:2], 1))], axis=2)
    line = np.cross(hom[:, 0], hom[:, 1])
    corners = np.cross(line[:, None], line[None])
    corners = corners[:, :, :2] / np.where(
        abs(corners[:, :, 2:]) < 1e-5, 1e-5, corners[:, :, 2:]
    )
    rel = ((corners - pts[:, None, 0]) * vec[:, None]).sum(2) / length[:, None] ** 2
    near = (rel > -0.45) & (rel < 1.45)
    near &= near.T.copy()
    for i, a in enumerate(horizontal):
        for b in horizontal[i + 1 :]:
            if abs(pts[a, :, 1].mean() - pts[b, :, 1].mean()) < 25:
                continue
            ends = vertical[near[a, vertical] & near[b, vertical]]
            for j, u in enumerate(ends):
                for v in ends[j + 1 :]:
                    if (
                        min(abs(rel[a, u] - rel[a, v]), abs(rel[b, u] - rel[b, v]))
                        < 0.55
                    ):
                        continue
                    q = np.float32(
                        [corners[a, u], corners[a, v], corners[b, v], corners[b, u]]
                    )
                    if cv.isContourConvex(q):
                        yield q


def proposals(frame, label, screen, classes, order, polygon):
    h, w = label.shape
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    sem = np.isin(label, classes).astype("uint8")
    boxes = devices(frame) if screen else []
    enhanced = cv.createCLAHE(3, (8, 8)).apply(gray)
    edges = cv.bitwise_or(cv.Canny(enhanced, 35, 100), cv.Canny(frame, 22, 65))
    rim = cv.dilate(edges, np.ones((5, 5), np.uint8))
    layers = [cv.morphologyEx(edges, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8)), sem]
    for im in (gray, enhanced, *cv.split(frame)):
        for t in (15, 28, 45, 65, 90, 120, 155, 185, 218):
            layers.append(cv.threshold(im, t, 255, cv.THRESH_BINARY)[1])
    seen = set()
    contours = [
        cv.findContours(layer, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]
        for layer in layers
    ]
    contours.extend(frames(ch) for ch in [enhanced, gray, *cv.split(frame)])
    for group in contours:
        for c in group:
            area = cv.contourArea(c) / (w * h)
            if not 0.007 < area < 0.84:
                continue
            hull = cv.convexHull(c)
            if cv.contourArea(c) < 0.76 * cv.contourArea(hull):
                continue
            for eps in (0.012, 0.025, 0.042):
                p = cv.approxPolyDP(hull, eps * cv.arcLength(hull, True), True)
                if len(p) != 4:
                    continue
                q = order(p)
                sig = tuple(np.int32(q.ravel() / 3))
                if sig in seen:
                    continue
                seen.add(sig)
                sides = np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)
                if (
                    sides.min() < 26
                    or max(sides / np.roll(sides, 2)) > 1.9
                    or sides.max() / sides.min() > 4.5
                ):
                    continue
                if np.any(q < 2) or np.any(q >= [w - 2, h - 2]):
                    continue
                fitted = edge_fit(q, edges, 6)
                if fitted is None:
                    continue
                q = fitted
                if (
                    np.any(q < 1)
                    or np.any(q >= [w - 1, h - 1])
                    or not cv.isContourConvex(q)
                ):
                    continue
                points = side_samples(q, np.array([0]))[:, :, 0]
                support = (cv.remap(rim, points, None, cv.INTER_NEAREST) > 0).mean(1)
                if min(support) < 0.51 or support.mean() < 0.74:
                    continue
                mask = polygon(label.shape, q)
                evidence = cv.mean(sem, mask=mask)[0]
                context = 0.0
                for box, conf in boxes:
                    span = box[1] - box[0]
                    if (
                        np.all(q >= box[0] - 0.08 * span)
                        and np.all(q <= box[1] + 0.08 * span)
                        and cv.contourArea(q) > 0.23 * np.prod(span)
                    ):
                        context = max(context, conf)
                if evidence < 0.48 and context < 0.30:
                    continue
                if not screen and (
                    max(sides / np.roll(sides, 2)) > 1.8
                    or abs(q[0, 1] - q[1, 1] - (q[3, 1] - q[2, 1])) > 0.18 * sides[1]
                ):
                    continue
                if (
                    not screen
                    and cv.mean(np.uint8(np.isin(label, [12, 148, 17, 18])), mask=mask)[
                        0
                    ]
                    > 0.04
                ):
                    continue
                # Prefer the lit aperture to an outer chassis with the same box prior.
                strip = side_samples(q, np.array([-4, -2, 2, 4]))
                values = cv.remap(gray, strip.reshape(320, 4, 2), None, cv.INTER_LINEAR)
                contrast = np.clip(
                    (values[:, 2:].mean() - values[:, :2].mean()) / 65, 0, 1
                )
                if screen:
                    contrast = 0.50 * contrast + 0.50 * np.clip(
                        (
                            values[:, 2:].reshape(4, -1).mean(1)
                            - values[:, :2].reshape(4, -1).mean(1)
                        ).min()
                        / 30,
                        0,
                        1,
                    )
                score = (
                    0.27 * max(evidence, context)
                    + 0.32 * support.mean()
                    + 0.18 * min(1, np.sqrt(area / 0.14))
                    + 0.15 * contrast
                    + 0.08 * min(1, context * 2 if screen else evidence)
                )
                if screen and evidence < 0.2 and context < 0.6:
                    score += 0.14 * min(1, area / 0.09) - 0.12 * contrast
                if screen:
                    # Prefer consistent dark trim over a bright chassis seam.
                    trim = values[:, :2].reshape(4, -1)
                    score -= 0.18 * np.clip(
                        (np.median(trim, axis=1).max() - 40) / 100, 0, 1
                    )
                    # Penalize a second continuous bezel just inside the proposed edge.
                    depth = min(24, int(0.14 * sides.min()))
                    scan = side_samples(q, np.arange(2, depth + 1))
                    bands = cv.remap(
                        gray, scan.reshape(320, -1, 2), None, cv.INTER_LINEAR
                    ).reshape(4, 80, -1)
                    dark = (bands < 38).mean(1)
                    if np.any((dark.max(1) > 0.85) & (dark.min(1) < 0.15)):
                        score -= 0.18
                yield q, float(min(0.999, score))


def register(src, q, ref, n, progress, polygon):
    """Absolute reference LK outside the aperture, with border validation."""
    gray = cv.cvtColor(ref, cv.COLOR_BGR2GRAY)
    h, w = gray.shape
    mask = polygon(gray.shape, q)
    dist = cv.distanceTransform(1 - mask, cv.DIST_L2, 3)
    allowed = np.uint8((dist > 8) & (dist < max(70, min(w, h) * 0.25)))
    anchors = cv.goodFeaturesToTrack(gray, 450, 0.003, 6, mask=allowed)
    if anchors is None or len(anchors) < 6:
        raise ValueError("Too few fixed features outside the panel")
    matrices = []
    quality = []
    quads = []
    cap = cv.VideoCapture(str(src))
    try:
        for i in range(n):
            if i % 4 == 0:
                progress("Tracking frame and bezel", i, n)
            ok, im = cap.read()
            if not ok:
                raise ValueError("Incomplete panel track")
            cur = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
            lk = {"winSize": (15, 15), "maxLevel": 3}
            f, st, err = cv.calcOpticalFlowPyrLK(gray, cur, anchors, None, **lk)
            b, bs, _ = cv.calcOpticalFlowPyrLK(cur, gray, f, None, **lk)
            valid = (
                (st * bs).ravel().astype(bool)
                & (np.linalg.norm(b - anchors, axis=2).ravel() < 1)
                & (err.ravel() < 22)
            )
            a = anchors[valid, 0]
            z = f[valid, 0]
            if len(a) < 6:
                raise ValueError("Lost peripheral anchors")
            M, inliers = cv.estimateAffinePartial2D(a, z, ransacReprojThreshold=2)
            edges = cv.bitwise_or(
                cv.Canny(cv.createCLAHE(3, (8, 8)).apply(cur), 35, 100),
                cv.Canny(im, 22, 65),
            )
            if M is None or inliers.sum() < 6 or inliers.mean() < 0.42:
                # Nearby displays can dominate sparse flow. An identity transform
                # needs independent evidence from both corners and all four edges.
                static = np.linalg.norm(a - z, axis=1) < 1.4
                fit = edge_fit(q, edges, 3)
                if static.sum() < 6 or fit is None or np.max(abs(fit - q)) > 2.5:
                    raise ValueError(f"Inconsistent frame motion at frame {i}")
                M = np.eye(3)[:2]
                inliers = static[:, None]
            H = np.vstack([M, [0, 0, 1]])
            keep = inliers.ravel() > 0
            residual = np.linalg.norm(project(a, H) - z, axis=1)
            if len(a) >= 16 and np.median(residual) > 0.38:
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
                        and np.max(abs(project(q, model) - project(q, H))) < 0.035 * w
                    ):
                        H, residual, keep = model, r, g.ravel() > 0
            pred = project(q, H)
            if np.max(abs(pred - q)) < 0.55:
                pred = q.copy()
            fit = edge_fit(pred, edges, 5)
            if fit is None and quads:
                # The panel may move independently of its support.
                fit = edge_fit(quads[-1], edges, 6)
                if fit is not None and np.max(abs(fit - pred)) > 12:
                    fit = None
            if fit is None:
                raise ValueError(f"Unverified panel edges at frame {i}")
            if np.max(abs(fit - pred)) > 1.6 and i:
                pred = fit
            if (
                np.any(pred < 1)
                or np.any(pred >= [w - 1, h - 1])
                or not cv.isContourConvex(pred)
            ):
                raise ValueError("Panel leaves the shot")
            matrices.append(cv.getPerspectiveTransform(q, np.float32(pred)))
            quality.append(
                [keep.sum(), keep.mean(), np.sqrt(np.mean(residual[keep] ** 2))]
            )
            quads.append(pred)
    finally:
        cap.release()
    return np.array(matrices), np.array(quality), np.float32(quads)
