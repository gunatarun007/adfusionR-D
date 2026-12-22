"""Experimental reference-frame candidates. Coordinates are always source pixels."""

from dataclasses import dataclass
import cv2 as cv
import numpy as np
from .geometry import infer
from .surfaces import segment, diagnostic

MODES = ("wall", "auto", "replace", "horizontal", "screen", "product")
TABLE = [15, 33, 45, 64, 70]
SCREEN = [74, 89, 130, 141, 143]
SIGN = [43, 100, 144]


@dataclass
class Candidate:
    mode: str
    q: np.ndarray
    score: float
    box: np.ndarray | None = None
    green: bool = False


def order(p):
    p = np.float32(p).reshape(4, 2)
    v = p - p.mean(0)
    p = p[np.argsort(np.arctan2(v[:, 1], v[:, 0]))]
    return np.roll(p, -int(np.argmin(p.sum(1))), axis=0).copy()


def key(frame):
    b, g, r = cv.split(frame.astype("int16"))
    return ((g > 90) & (g > r * 1.18) & (g > b * 1.45)).astype("uint8")


def polygon(shape, q):
    return cv.fillConvexPoly(np.zeros(shape, np.uint8), np.int32(np.rint(q)), 1)


def panels(frame, label, mode):
    h, w = label.shape
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    edges = cv.Canny(gray, 42, 118)
    green = key(frame)
    sem = np.isin(label, SCREEN if mode == "screen" else SIGN).astype("uint8")
    layers = [cv.morphologyEx(edges, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))]
    for t in [35, 75, 140, 205]:
        layers.append(cv.threshold(gray, t, 255, cv.THRESH_BINARY)[1])
    if mode == "replace":
        layers.append(cv.morphologyEx(sem, cv.MORPH_CLOSE, np.ones((13, 13), np.uint8)))
    if mode == "screen":
        layers.insert(0, green)
    seen = set()
    for index, layer in enumerate(layers):
        for c in cv.findContours(layer, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
            if cv.contourArea(c) < 0.006 * w * h:
                continue
            p = cv.approxPolyDP(c, 0.018 * cv.arcLength(c, True), True)
            if mode == "replace" and len(p) > 4:
                hull = cv.convexHull(c)
                if cv.contourArea(c) > 0.78 * cv.contourArea(hull):
                    p = cv.approxPolyDP(hull, 0.026 * cv.arcLength(hull, True), True)
            if len(p) != 4 or not cv.isContourConvex(p):
                continue
            q = order(p)
            sig = tuple(np.int32(q.ravel() / 5))
            if sig in seen:
                continue
            seen.add(sig)
            sides = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)
            if (
                sides.min() < 28
                or np.max(sides / np.roll(sides, 2)) > 1.65
                or np.any(q < 3)
                or np.any(q >= [w - 3, h - 3])
            ):
                continue
            aspect = sides[::2].mean() / sides[1::2].mean()
            if not 0.38 < aspect < 3.6:
                continue
            mask = polygon(label.shape, q)
            evidence = cv.mean(sem, mask=mask)[0]
            keyed = (
                mode == "screen" and index == 0 and cv.mean(green, mask=mask)[0] > 0.89
            )
            if keyed and evidence < 0.28:
                ring = cv.dilate(mask, np.ones((11, 11), np.uint8)) - mask
                if (
                    aspect < 1.15
                    or aspect > 2.4
                    or np.std(gray[mask > 0]) > 26
                    or np.median(gray[ring > 0]) > 95
                ):
                    continue
            elif not keyed and evidence < 0.58:
                continue
            if mode == "screen" and not keyed and aspect < 1.05:
                continue
            # All four borders must have image evidence independent of the class mask.
            border = np.zeros_like(edges)
            cv.polylines(border, [np.int32(q)], True, 1, 1)
            support = (
                cv.mean(cv.dilate(edges, np.ones((5, 5), np.uint8)), mask=border)[0]
                / 255
            )
            rim = cv.dilate(edges, np.ones((5, 5), np.uint8))
            line_scores = []
            for start, end in zip(q, np.roll(q, -1, axis=0)):
                xs, ys = np.rint(np.linspace(start, end, 80)).astype(int).T
                line_scores.append(float(np.mean(rim[ys, xs] > 0)))
            if (support < 0.72 or min(line_scores) < 0.54) and not keyed:
                continue
            if (
                mode == "replace"
                and cv.mean(
                    np.uint8(np.isin(label, [12, 148, 17, 18])),
                    mask=cv.dilate(border, np.ones((11, 11), np.uint8)),
                )[0]
                > 0.045
            ):
                continue
            size = cv.contourArea(q) / (w * h)
            score = (
                0.35 * evidence
                + 0.3 * support
                + 0.25 * min(1, np.sqrt(size / 0.10))
                + 0.1 * keyed
            )
            yield Candidate(mode, q, float(score), green=keyed)


def plane(frame, label, mode, aspect):
    h, w = label.shape
    paired, _ = infer(frame)
    d = paired.mean(0)
    f = max(w, h)
    Y, X = np.indices((h, w))
    edges = cv.Canny(frame, 48, 120) > 0
    for ids in [TABLE] if mode == "product" else [TABLE, [3]]:
        mask = np.isin(label, ids)
        if mask.mean() < 0.012:
            continue
        y, x = np.where(mask)
        a = np.stack([(x - w / 2) / f, (y - h / 2) / f, np.ones_like(x)], 1)[::8]
        z = d[y, x][::8]
        weights = np.ones_like(z)
        for _ in range(4):
            n = np.linalg.lstsq(a * weights[:, None], z * weights, rcond=None)[0]
            err = np.abs(a @ n - z)
            weights = np.minimum(1, (np.median(err) + 1e-5) * 2 / (err + 1e-6))
        if n[1] <= 0 or abs(n[0]) > n[1] * 0.85 or np.ptp(z) < np.ptp(d) * 0.012:
            continue
        if np.median(err) > 0.20 * np.ptp(z):
            continue
        # Relative disparity has unknown offset. Bound pitch with a weak camera prior.
        normal = np.array(
            [np.clip(n[0] / n[1], -0.2, 0.2), 1, np.clip(n[2] / n[1], 0.04, 0.65)]
        )
        normal /= np.linalg.norm(normal)
        right = np.cross(normal, [0, 0, 1])
        right /= np.linalg.norm(right)
        far = np.cross(right, normal)

        def project(v):
            return np.float32(v[..., :2] / v[..., 2:] * f + [w / 2, h / 2])

        clean = cv.erode(np.uint8(mask & ~edges), np.ones((5, 5), np.uint8))
        for ratio in (0.48, 0.26):
            dist = cv.distanceTransform(
                cv.resize(
                    clean, None, fx=1, fy=1 / ratio, interpolation=cv.INTER_NEAREST
                ),
                cv.DIST_L2,
                5,
            )
            for _ in range(8):
                _, rad, _, (cx, cy) = cv.minMaxLoc(dist)
                if rad < max(18, w * 0.024):
                    break
                cv.circle(dist, (cx, cy), int(rad), 0, -1)
                cy = int(cy * ratio)
                center = np.array([(cx - w / 2) / f, (cy - h / 2) / f, 1])
                if center @ normal < 0.15:
                    continue
                for scale in [1, 0.76, 0.55]:
                    half = min(rad * 0.82, w * 0.10) * scale / f
                    if mode == "product":
                        half *= 0.50
                    front = center - far * half * 0.52
                    back = center + far * half * 0.52
                    if mode != "product":
                        front = center - far * half / aspect
                        back = center + far * half / aspect
                    base = np.array(
                        [
                            back - half * right,
                            back + half * right,
                            front + half * right,
                            front - half * right,
                        ]
                    )
                    q = project(base)
                    if np.any(q < 3) or np.any(q >= [w - 3, h - 3]):
                        continue
                    region = polygon(label.shape, q)
                    if cv.mean(clean, mask=region)[0] < 0.98:
                        continue
                    box = None
                    if mode == "product":
                        box = project(np.vstack([base, base - normal * 2.9 * half]))
                        hull = cv.convexHull(box).reshape(-1, 2)
                        if abs(normal[0]) > 0.15:
                            continue
                        if np.any(box < 4) or np.any(box >= [w - 4, h - 4]):
                            continue
                        if (
                            cv.mean(
                                np.uint8(np.isin(label, [12, 74, 89, 143])),
                                mask=polygon(label.shape, hull),
                            )[0]
                            > 0.01
                        ):
                            continue
                        q = box[[7, 6, 2, 3]]
                    area = cv.contourArea(q) / (h * w)
                    if area < 0.003 or np.ptp(q[:, 1]) < 18:
                        continue
                    yield Candidate(
                        mode,
                        q,
                        float(0.55 + min(0.35, area * 7) - np.median(err) / np.ptp(z)),
                        box,
                    )
                    break


def discover(frame, mode, aspect, out):
    label = cv.resize(
        segment([frame])[0, 1], frame.shape[1::-1], interpolation=cv.INTER_NEAREST
    ).astype("uint8")
    candidates = []
    reasons = {}
    mask = np.zeros_like(label, bool)
    modes = ["screen", "replace", "horizontal"] if mode == "auto" else [mode]
    for m in modes:
        mask |= np.isin(
            label,
            SCREEN
            if m == "screen"
            else SIGN
            if m == "replace"
            else TABLE
            if m == "product"
            else TABLE + [3],
        )
        found = list(
            panels(frame, label, m)
            if m in ("screen", "replace")
            else plane(frame, label, m, aspect)
        )
        if not found:
            reasons[m + " lacks supported boundaries or clear plane"] = 1
        candidates += found
    candidates.sort(key=lambda x: x.score, reverse=True)
    chosen = candidates[0] if candidates else None
    wall_score = min(0.76, 0.48 + float((label == 0).mean()) * 0.65)
    if mode == "auto" and chosen and chosen.score < wall_score:
        reasons["Wall evidence stronger than experimental candidates"] = 1
        chosen = None
    diagnostic(
        out,
        frame,
        mask,
        [c.q for c in candidates[:18]],
        chosen.q if chosen else None,
        reasons,
        cv.connectedComponents(mask.astype("uint8"))[0] - 1,
    )
    return chosen
