"""Opt-in planar and cuboid compositing for the local research worker."""

import json

import cv2 as cv
import numpy as np

from .human import Hybrid
from .motion import matte
from .motion import process as wall
from .motion_tracking import project, track
from .opportunities import discover, polygon
from .render import encoder
from .temporal import Print, shutter


def aligned(src, choice, ref, n, progress):
    if choice.mode in ("screen", "replace"):
        from .replacement import register

        return register(src, choice.q, ref, n, progress, polygon)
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
    return H, Q, qs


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
    from . import recovery

    choice = None
    if mode not in ("screen", "replace"):
        choice = discover(ref, mode, art.shape[1] / art.shape[0], out)
    target = choice.mode if choice else mode
    if target in ("screen", "replace"):
        choice, ref, index = recovery.discover_sequence(src, n, target, out)
    if not choice:
        raise ValueError(
            "No reliable "
            + mode
            + " candidate. Check the excluded regions and active boundaries."
        )
    lock = None
    if choice.mode in ("screen", "replace"):
        H, Q, qs, lock = recovery.track(src, choice, ref, index, n, progress)
    else:
        H, Q, qs = aligned(src, choice, ref, n, progress)
    mode = choice.mode
    if mode in ("screen", "replace"):
        from .creative import prepare

        progress("Adapting creative to the rectified surface")
        art = prepare(art, choice.q, ref.shape, out)
    printlayer = Print(art, qs, fitted=mode in ("screen", "replace"))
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
            if mode == "replace":
                # For printed panels, protect
                # compact changes that continue into the surrounding scene.
                inside = polygon(diff.shape, local)
                outside = cv.dilate(inside, np.ones((9, 9), np.uint8)) == 0
                count, labels = cv.connectedComponents(np.uint8(diff > 32))
                support = np.bincount(labels[outside], minlength=count)
                interior = np.bincount(labels[inside > 0], minlength=count)
                keep = (support > 45) & (interior < inside.sum() * 0.40)
                keep[0] = False
                m = cv.GaussianBlur(np.float32(keep[labels]), (3, 3), 0.7)
            (u, v), p = hybrid.detect(frame, q)
            people = np.zeros_like(m)
            xx, yy = max(x, u), max(y, v)
            rr, bb = min(r, u + p.shape[1]), min(b, v + p.shape[0])
            if xx < rr and yy < bb:
                people[yy - y : bb - y, xx - x : rr - x] = p[
                    yy - v : bb - v, xx - u : rr - u
                ]
            if mode == "screen":
                m = recovery.screen_mask(people, polygon(diff.shape, local), patch)
                people.fill(0)
            elif mode == "replace":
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
                warp = cv.getPerspectiveTransform(printlayer.rect, target * 2 + 0.5)

                def sample(tex, warp=warp, big=big, size=size):
                    return cv.resize(
                        cv.warpPerspective(tex, warp, big),
                        size,
                        interpolation=cv.INTER_AREA,
                    )

                alpha = sample(np.ones(printlayer.rgb.shape[:2], np.float32))
                rgb = sample(printlayer.rgb)
                if mode == "horizontal":
                    gray = cv.cvtColor(base, cv.COLOR_BGR2GRAY).astype("float32")
                    smooth = cv.GaussianBlur(gray, (0, 0), 6)
                    rgb *= np.clip((smooth / 210) ** 0.65, 0.32, 1.05)[:, :, None]
                    rgb += ((gray - smooth) * 0.42 * alpha)[:, :, None]
                elif mode == "screen":
                    # Emission and a fixed black floor, independent of playback.
                    rgb = rgb * 0.97 + alpha[:, :, None] * 5
                else:
                    if i == 0:
                        value = cv.mean(base, mask=np.uint8(alpha > 0.5))[:3]
                        gain = float(np.clip(np.mean(value) / 150, 0.67, 1.12))
                    rgb *= gain

                def expose(a, vel=vel):
                    return cv.filter2D(
                        cv.GaussianBlur(a, (3, 3), 0.52), -1, shutter(vel)
                    )

                if mode == "screen":
                    from .surface_lock import composite_screen

                    layer = composite_screen(patch, local, rgb, alpha, expose)
                else:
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
        "surface_lock": lock,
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
