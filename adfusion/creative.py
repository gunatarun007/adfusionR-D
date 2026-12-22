"""Single-reference, non-metric rectangular surface and creative fitting."""

import json
import math
from time import perf_counter

import cv2 as cv
import numpy as np

from .geometry import intrinsics

UNIT = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])


def parse_ratio(text):
    if text is None or not text.strip():
        return None
    try:
        parts = [float(x) for x in text.split(":")]
        if len(parts) not in (1, 2) or not all(
            math.isfinite(x) and x > 0 for x in parts
        ):
            raise ValueError
        r = parts[0] / parts[-1] if len(parts) == 2 else parts[0]
        if not 1 / 32 <= r <= 32:
            raise ValueError
        return r
    except ValueError:
        raise ValueError(
            "Use a positive ratio from 1:32 to 32:1, such as 16:9 or 1.85."
        ) from None


def estimate(q, shape):
    h, w = shape[:2]
    q = np.float32(q)
    if not np.isfinite(q).all() or not cv.isContourConvex(q) or cv.contourArea(q) < 4:
        raise ValueError("Degenerate surface")
    sides = np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)
    apparent = sides[1::2].mean() / sides[::2].mean()

    # H maps a unit square to the image. With square pixels the ratio of
    # column norms after K^-1 is the physical width/height of a rectangle.
    def solve(points):
        normalized = np.float32((points - [w / 2, h / 2]) / max(h, w))
        a, b = cv.getPerspectiveTransform(UNIT, normalized)[:, :2].T
        vp = [x[:2] / x[2] if abs(x[2]) > 1e-6 else None for x in (a, b)]
        f, method = intrinsics(*vp)

        def ratio(f):
            k = [1, 1, f]
            return np.linalg.norm(a * k) / max(1e-10, np.linalg.norm(b * k))

        return ratio(f), method, ratio(0.57), ratio(1.6)

    raw, method, lo, hi = solve(q)
    trials = np.array(
        [solve(q + d.reshape(4, 2))[0] for d in np.vstack([np.eye(8), -np.eye(8)])]
    )
    noise = np.percentile(abs(np.log(np.maximum(trials, 1e-8) / max(raw, 1e-8))), 90)
    prior = method.startswith("uncalibrated")
    sensitivity = abs(math.log(max(lo, 1e-8) / max(hi, 1e-8)))
    score = float(
        np.clip(math.exp(-5 * noise - (1.6 if prior else 0.6) * sensitivity), 0, 1)
    )
    if prior:
        score = min(0.64, score)
    if score < 0.45 and not prior and 0.25 < raw / apparent < 4:
        raw = float(np.median([raw, lo, hi, *trials]))
        method = "Low confidence · median rectified estimate"
    elif not 1 / 32 <= raw <= 32 or score < 0.45:
        raw = float(apparent)
        method = "Low confidence · mean opposite edges"
        score = min(score, 0.44)
    return {
        "estimated": float(raw),
        "confidence": round(score, 3),
        "method": method,
        "apparent_px": [
            round(float(sides[1::2].mean())),
            round(float(sides[::2].mean())),
        ],
    }


def choose(images, ratio):
    return min(
        range(len(images)),
        key=lambda i: abs(math.log(images[i].shape[1] / images[i].shape[0] / ratio)),
    )


def layout(image, ratio, long_side=1280, allow_reflow=True):
    """Only move complete blocks separated by a wide, solid background gutter."""
    h, w = image.shape[:2]
    width, height = (
        max(1, round(long_side * min(1, ratio))),
        max(1, round(long_side * min(1, 1 / ratio))),
    )
    rim = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])
    colors, counts = np.unique(rim, axis=0, return_counts=True)
    color = colors[counts.argmax()]
    flat = counts.max() > 0.65 * len(rim)
    canvas = np.full((height, width, 3), color, np.uint8)
    if not flat:
        canvas[:] = np.median(rim, axis=0).astype(np.uint8)
    blocks = []

    def place(src, x, y, slots):
        sh, sw = src.shape[:2]
        scale = min(slots[0] / sw, slots[1] / sh)
        dw, dh = max(1, round(sw * scale)), max(1, round(sh * scale))
        x += (slots[0] - dw) // 2
        y += (slots[1] - dh) // 2
        canvas[y : y + dh, x : x + dw] = cv.resize(
            src, (dw, dh), interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_CUBIC
        )
        blocks.append(
            {
                "source_px": [sw, sh],
                "rect": [x, y, dw, dh],
                "scale_error": abs(dw * sh / (dh * sw) - 1),
            }
        )

    # Find an uninterrupted separator. Keep every non-background pixel,
    # including small legal lines. Ambiguous artwork stays intact.
    if flat and allow_reflow and ratio > 1.45 and w / h < 0.95 and min(h, w) >= 100:
        ink = np.any(image != color, axis=2)
        rows = np.flatnonzero(ink.any(1))
        cuts = np.where(
            (np.diff(rows) > 0.035 * h)
            & (rows[:-1] > 0.24 * h)
            & (rows[:-1] < 0.65 * h)
        )[0]
        if len(cuts) == 1:
            i = cuts[0]
            top = image[rows[0] : rows[i] + 1]
            bottom = image[rows[i + 1] : rows[-1] + 1]
            if min(len(top), len(bottom)) > 0.12 * h:
                gap = round(width * 0.04)
                slot = (width - 3 * gap) // 2
                if (
                    min(slot / w, 0.86 * height / max(len(top), len(bottom)))
                    > 0.95 * height / h
                ):
                    for j, part in enumerate([top, bottom]):
                        place(
                            part,
                            gap + j * (slot + gap),
                            (height - round(height * 0.88)) // 2,
                            (slot, round(height * 0.88)),
                        )

    if not blocks:
        place(image, 0, 0, (width, height))
    return canvas, {
        "layout": "Responsive blocks"
        if len(blocks) > 1
        else "Full artwork · extended background",
        "canvas_px": [width, height],
        "blocks": blocks,
        "content_crop": 0,
    }


def prepare(primary, q, shape, out):
    started = perf_counter()
    config = out / "formats.json"
    options = json.loads(config.read_text()) if config.exists() else {}
    meta = estimate(q, shape)
    override = parse_ratio(options.get("ratio"))
    ratio = override or meta["estimated"]
    images = [primary]
    for i in range(options.get("extra", 0)):
        other = cv.imread(str(out / f"format-{i}.png"))
        if other is None:
            raise ValueError("Missing creative variant")
        images.append(other)
    selected = choose(images, ratio)
    canvas, info = layout(
        images[selected],
        ratio,
        allow_reflow=len(images) == 1
        and (override is not None or meta["confidence"] >= 0.45),
    )
    meta.update(
        info, ratio=ratio, override=override, selected=selected + 1, formats=len(images)
    )
    if not cv.imwrite(str(out / "adapted.png"), canvas):
        raise ValueError("Cannot save adapted artwork")
    meta["adapt_ms"] = round(1000 * (perf_counter() - started), 2)
    (out / "creative.json").write_text(json.dumps(meta, indent=2))
    return canvas
