"""Build a motion-compensated background and rank unobstructed panels."""

import cv2 as cv
import numpy as np

from .motion_tracking import project


def mosaic(src, transforms):
    cap = cv.VideoCapture(str(src))
    stack = []
    for i, H in enumerate(transforms):
        if not cap.grab():
            raise ValueError("Incomplete source")
        if i % max(1, len(transforms) // 31) == 0:
            f = cv.resize(cap.retrieve()[1], (944, 531), interpolation=cv.INTER_AREA)
            stack.append(
                cv.warpPerspective(
                    f, H, (944, 300), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
                )
            )
    cap.release()
    stack = np.stack(stack)
    base = np.median(stack, axis=0).astype("uint8")
    loss = (np.abs(stack.astype("int16") - base).max(3) > 13).mean(0)
    gray = cv.cvtColor(base, cv.COLOR_BGR2GRAY)
    edges = cv.Canny(gray, 18, 42)
    # Reject seams, persistent clutter and regions outside the common field.
    wall = (
        (cv.dilate(edges, None, iterations=2) == 0)
        & (gray > 35)
        & (gray < 245)
        & (loss < 0.25)
    )
    return base, wall, loss, edges


def choose(wall, loss, edges, aspect, transforms):
    def area(img):
        s = cv.integral(img.astype("float32"), sdepth=cv.CV_64F)
        return lambda x, y, w, h: (
            (s[y + h, x + w] - s[y, x + w] - s[y + h, x] + s[y, x]) / (w * h)
        )

    valid = area(wall)
    cost = area(loss)
    lines = cv.HoughLinesP(edges, 1, np.pi / 720, 40, minLineLength=68, maxLineGap=6)
    slopes = [
        (v - y) / (u - x)
        for x, y, u, v in ([] if lines is None else lines[:, 0])
        if abs(u - x) > 68 and abs(v - y) < abs(u - x) * 0.1
    ]
    slope = float(np.median(slopes)) if slopes else 0.0
    options = []
    for h in range(72, 145, 4):
        w = round(h * aspect)
        for y in range(24, 278 - h, 4):
            for x in range(16, 928 - w, 4):
                c = valid(x - 3, y - 3, w + 6, h + 6)
                if c < 0.992:
                    continue
                loss_rate = cost(x, y, w, h)
                if loss_rate > 0.14:
                    continue
                score = h / 120 + 2 * c - loss_rate - 0.0008 * abs(y + h / 2 - 176)
                options.append((score, x, y, w, h))
    for score, x, y, w, h in sorted(options, reverse=True):
        quad = np.float32(
            [[x, y], [x + w, y + w * slope], [x + w, y + h + w * slope], [x, y + h]]
        )
        track = np.array([project(quad, H) for H in transforms])
        if np.all((track > 12) & (track < [932, 519])):
            return (
                quad,
                track,
                {"count": len(options), "score": float(score), "slope": slope},
            )
    raise ValueError("No clear panel visible for entire shot")
