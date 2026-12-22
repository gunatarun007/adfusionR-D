"""Opt-in planar and cuboid compositing for the local research worker."""

import json

import cv2 as cv
import numpy as np

from .human import Hybrid
from .motion import matte
from .motion import process as wall
from .motion_tracking import project, track
from .opportunities import discover, key, order, polygon
from .render import encoder
from .temporal import Print, shutter


def aligned(src, choice, ref, n, progress):
    h, w = ref.shape[:2]
    H, Q, _, _ = track(src, "similarity", band=1.0, size=(w, h), progress=progress)
    if len(H) != n:
        raise ValueError("Incomplete camera track")
    qs = np.array([project(choice.q, m) for m in H])
    if np.max(np.linalg.norm(qs - choice.q, axis=2)) < 0.65:
        H[:] = np.eye(3)
        qs[:] = choice.q
    if choice.mode == "product" and np.max(np.abs(qs - choice.q)) > 2:
        raise ValueError("Product needs a locked shot to avoid depth parallax")
    if np.any(qs < 1) or np.any(qs >= [w - 1, h - 1]):
        raise ValueError("Surface leaves the shot")
    if choice.green:
        # Prefer the active border over unrelated camera features for a moving laptop.
        cap = cv.VideoCapture(str(src))
        try:
            for i, q in enumerate(qs):
                ok, im = cap.read()
                if not ok:
                    raise ValueError("Missing screen frame")
                options = []
                for c in cv.findContours(
                    key(im), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
                )[0]:
                    if cv.contourArea(c) < cv.contourArea(q) * 0.65:
                        continue
                    p = cv.approxPolyDP(c, 0.015 * cv.arcLength(c, True), True)
                    if len(p) == 4 and cv.isContourConvex(p):
                        options.append(order(p))
                if options:
                    p = min(options, key=lambda x: np.linalg.norm(x - q))
                    if np.max(abs(p - q)) < 0.06 * w and np.max(abs(p - q)) > 1.25:
                        qs[i] = p
                        H[i] = cv.getPerspectiveTransform(choice.q, p)
                if cv.mean(key(im), mask=polygon((h, w), qs[i]))[0] < 0.60:
                    raise ValueError("Lost active screen")
        finally:
            cap.release()
    return H, Q, qs


def artwork(art, q):
    # Contain the full creative and extend its background over a wide display.
    a = np.linalg.norm(q[1] - q[0]) / max(1, np.linalg.norm(q[3] - q[0]))
    h, w = art.shape[:2]
    width = max(w, int(h * a))
    height = max(h, int(w / a))
    if max(width, height) > 2048:
        scale = 2048 / max(width, height)
        art = cv.resize(
            art,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv.INTER_AREA,
        )
        width, height = int(width * scale), int(height * scale)
        h, w = art.shape[:2]
    y, x = (height - h) // 2, (width - w) // 2
    base = cv.resize(art, (width, height))
    base = cv.GaussianBlur(cv.resize(base, (40, 40)), (0, 0), 6)
    base = cv.resize(base, (width, height))
    base[y : y + h, x : x + w] = art
    return base


def carton(patch, points, art, light):
    # Perspective-projected 3D cuboid, floor footprint, soft cast and contact shadows.
    size = patch.shape[1::-1]
    base = points[:4]
    shadow = polygon(
        patch.shape[:2],
        cv.convexHull(np.vstack([base, base + [9.0, 3.0]]).astype("float32"))[:, 0],
    ).astype("float32")
    result = patch.astype("float32") * (
        1
        - 0.23 * cv.GaussianBlur(shadow, (0, 0), 5)[:, :, None]
        - 0.18 * cv.GaussianBlur(shadow, (0, 0), 1.5)[:, :, None]
    )
    alpha = np.zeros(patch.shape[:2], np.float32)
    for face, gain in [
        ([4, 5, 6, 7], 1.08),
        ([4, 7, 3, 0], 0.72),
        ([6, 5, 1, 2], 0.82),
        ([7, 6, 2, 3], 0.98),
    ]:
        q = points[face]
        if cv.contourArea(q, oriented=True) <= 0:
            continue
        m = polygon(alpha.shape, q).astype("float32")
        if face[0] == 7:
            h, w = art.shape[:2]
            tex = cv.warpPerspective(
                art,
                cv.getPerspectiveTransform(
                    np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]), q
                ),
                size,
                borderMode=cv.BORDER_REPLICATE,
            )
        else:
            tex = np.median(art[:4], axis=(0, 1))
        result[m > 0] = (
            tex[m > 0] * light * gain if tex.ndim == 3 else tex * light * gain
        )
        alpha = np.maximum(m, alpha)
    return cv.GaussianBlur(result, (3, 3), 0.6), alpha


def compose(src, artfile, out, person, rate, progress, mode):
    cv.setNumThreads(3)
    cap = cv.VideoCapture(str(src))
    n = int(cap.get(7))
    ok, ref = cap.read()
    cap.release()
    if not ok:
        raise ValueError("Missing reference")
    h, w = ref.shape[:2]
    art = cv.imread(str(artfile))
    progress("Classifying surfaces and fitting planes")
    choice = discover(ref, mode, art.shape[1] / art.shape[0], out)
    if not choice:
        raise ValueError(
            "No reliable "
            + mode
            + " candidate. Check the excluded regions and active boundaries."
        )
    H, Q, qs = aligned(src, choice, ref, n, progress)
    mode = choice.mode
    if mode in ("screen", "replace"):
        art = artwork(art, choice.q)
    printlayer = Print(art, qs)
    hybrid = Hybrid(person)
    coverage = []
    changes = []
    prev = None
    writers = {}
    cap = cv.VideoCapture(str(src))
    light = float(np.clip(np.median(ref) / 175, 0.55, 1.05))
    try:
        for name in ("adfusion_output", "tracking_preview", "segmentation_preview"):
            writers[name] = encoder(
                out / ("motion_" + name + ".mp4"),
                (w, h),
                rate,
                src,
                crf=11 if name == "adfusion_output" else 17,
            )
        for i, (matrix, q) in enumerate(zip(H, qs)):
            if i % 4 == 0:
                progress("Rendering " + mode, i, n)
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Missing frame")
            box = project(choice.box, matrix) if choice.box is not None else None
            bounds = box if box is not None else q
            origin = np.maximum(0, np.int32(bounds.min(0)) - 16)
            x, y = origin
            r, b = np.minimum([w, h], np.int32(bounds.max(0)) + 17)
            sl = np.s_[y:b, x:r]
            patch = frame[sl].copy()
            size = (r - x, b - y)
            local = np.float32(q - origin)
            transform = matrix.copy()
            transform[:2] -= origin[:, None] * matrix[2]
            base = cv.warpPerspective(
                ref, transform, size, borderMode=cv.BORDER_REPLICATE
            )
            diff = cv.absdiff(
                cv.GaussianBlur(base, (5, 5), 1), cv.GaussianBlur(patch, (5, 5), 1)
            ).max(2)
            vel = (q - qs[max(i - 1, 0)]).mean(0)
            _, m = printlayer.foreground(
                patch, base, local, lambda a, b: matte(a, cv.GaussianBlur(b, (5, 5), 1))
            )
            if mode in ("screen", "replace"):
                if choice.green:
                    m = 1 - cv.dilate(key(patch), np.ones((3, 3), np.uint8)).astype(
                        "float32"
                    )
                    m[polygon(m.shape, local) == 0] = 0
                else:
                    # Content changes alone are not evidence of foreground on a digital display.
                    # Keep changes connected to moving objects outside the panel.
                    inside = polygon(diff.shape, local)
                    outside = cv.dilate(inside, np.ones((15, 15), np.uint8)) == 0
                    count, labels = cv.connectedComponents(np.uint8(diff > 32))
                    support = np.bincount(labels[outside], minlength=count)
                    support[0] = 0
                    m = cv.GaussianBlur(np.float32(support[labels] > 55), (3, 3), 0.7)
            (u, v), p = hybrid.detect(frame, q)
            people = np.zeros_like(m)
            xx, yy = max(x, u), max(y, v)
            rr, bb = min(r, u + p.shape[1]), min(b, v + p.shape[0])
            if xx < rr and yy < bb:
                people[yy - y : bb - y, xx - x : rr - x] = p[
                    yy - v : bb - v, xx - u : rr - u
                ]
            if mode in ("screen", "replace"):
                people *= cv.dilate(np.float32(diff > 20), np.ones((5, 5), np.uint8))
                # Ignore people depicted inside an advertisement.
                count, labels = cv.connectedComponents(np.uint8(people > 0.3))
                support = np.bincount(
                    labels[polygon(diff.shape, local) == 0], minlength=count
                )
                support[0] = 0
                people *= support[labels] > 32
            m = np.maximum(m, np.clip((people - 0.32) * 4, 0, 1))
            if box is not None:
                layer, alpha = carton(patch, np.float32(box - origin), art, light)
            else:
                big = (size[0] * 2, size[1] * 2)
                target = local
                if choice.green:
                    target = local.mean(0) + (local - local.mean(0)) * 1.06
                warp = cv.getPerspectiveTransform(printlayer.rect, target * 2 + 0.5)

                def sample(tex, warp=warp, big=big, size=size):
                    return cv.resize(
                        cv.warpPerspective(tex, warp, big),
                        size,
                        interpolation=cv.INTER_AREA,
                    )

                alpha = sample(np.ones(printlayer.rgb.shape[:2], np.float32))
                rgb = sample(printlayer.rgb)
                if choice.green:
                    gate = cv.dilate(key(patch), np.ones((3, 3), np.uint8))
                    gate *= cv.dilate(
                        polygon(diff.shape, local), np.ones((11, 11), np.uint8)
                    )
                    alpha *= gate
                    rgb *= gate[:, :, None]
                if mode == "horizontal":
                    gray = cv.cvtColor(base, cv.COLOR_BGR2GRAY).astype("float32")
                    smooth = cv.GaussianBlur(gray, (0, 0), 6)
                    rgb *= np.clip((smooth / 210) ** 0.65, 0.32, 1.05)[:, :, None]
                    rgb += ((gray - smooth) * 0.42 * alpha)[:, :, None]
                else:
                    value = cv.mean(base, mask=np.uint8(alpha > 0.5))[:3]
                    if i == 0:
                        gain = float(np.clip(np.mean(value) / 150, 0.67, 1.12))
                    rgb *= gain
                    if mode == "screen" and not choice.green:
                        rgb += (
                            np.maximum(0, base.astype("float32") - 240)
                            * 0.2
                            * alpha[:, :, None]
                        )

                def expose(a, vel=vel):
                    return cv.filter2D(
                        cv.GaussianBlur(a, (3, 3), 0.52), -1, shutter(vel)
                    )

                alpha = expose(alpha)
                layer = expose(rgb) + patch * (1 - alpha[:, :, None])
            coverage.append(float((alpha * m).sum() / max(1, alpha.sum())))
            preview = frame.copy()
            cv.polylines(preview, [np.int32(q)], True, (255, 160, 10), 2, cv.LINE_AA)
            if box is not None:
                for j in range(4):
                    cv.line(
                        preview,
                        tuple(np.int32(box[j])),
                        tuple(np.int32(box[j + 4])),
                        (0, 230, 255),
                        1,
                    )
            maskview = frame.copy()
            maskview[sl] = np.uint8(
                patch * 0.55 + np.stack([alpha * 95, m * 105, alpha * m * 105], 2)
            )
            frame[sl] = np.uint8(
                np.clip(patch + (layer - patch) * (1 - m[:, :, None]) + 0.5, 0, 255)
            )
            tile = cv.warpPerspective(
                frame,
                cv.getPerspectiveTransform(
                    q, np.float32([[0, 0], [95, 0], [95, 95], [0, 95]])
                ),
                (96, 96),
            )[7:-7, 7:-7]
            if prev is not None:
                changes.append(float(cv.absdiff(tile, prev).mean()))
            prev = tile
            for p, im in zip(writers.values(), [frame, preview, maskview]):
                p.stdin.write(im.tobytes())
    finally:
        cap.release()
        for p in writers.values():
            p.stdin.close()
        codes = [p.wait() for p in writers.values()]
    if any(codes):
        raise RuntimeError("Encoding failed")
    if np.mean(coverage) > 0.32:
        raise ValueError("Excess interference or unstable foreground alignment")
    np.savez(
        out / "motion.npz",
        matrices=H,
        quads=qs,
        quality=Q,
        coverage=coverage,
        in_frame=np.ones(n),
    )
    metrics = {
        "method": mode,
        "person_calls": hybrid.calls,
        "peak_occlusion": max(coverage),
        "inlier_rmse_median_px": float(np.median(Q[:, 2])),
        "frames": n,
        "score": choice.score,
        "rectified_mae": float(np.mean(changes)),
        "mean_occlusion": float(np.mean(coverage)),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


def run(src, art, out, person, rate, progress, mode):
    if mode != "wall":
        try:
            return compose(src, art, out, person, rate, progress, mode)
        except ValueError:
            if mode != "auto":
                raise
    progress("Evaluating wall placement")
    return wall(
        src,
        art,
        out,
        "robust",
        person,
        playground=True,
        progress=progress,
        source_rate=rate,
    )
