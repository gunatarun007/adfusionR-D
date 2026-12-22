"""Offline reference selection and exterior-supported planar re-registration."""

import json

import cv2 as cv
import numpy as np

from .opportunities import SCREEN, SIGN, panels
from .replacement import side_samples
from .surface_lock import aperture, landmarks, locate, stabilize
from .surfaces import diagnostic, segment


def overlap(a, b):
    common = cv.intersectConvexConvex(a, b)[0]
    return common / max(1.0, cv.contourArea(a) + cv.contourArea(b) - common)


def rim(frame, q, screen, close=False):
    # Check the full perimeter, including the ends of each line. A good
    # median fit can otherwise conceal a curved top or a stepped cutout.
    pts = side_samples(q, np.array([-1.5, -1.5, 1.5, 1.5] if close else [-3, -2, 2, 3]))
    val = cv.remap(frame, pts.reshape(320, 4, 2), None, 1).astype(float)
    delta = (val[:, 2:].mean(1) - val[:, :2].mean(1)).reshape(4, 80, 3)
    strength = (delta if screen else abs(delta)).max(2)
    good = strength > 16
    return float(good.mean(1).min()), float(good.reshape(4, 8, 10).mean(2).min())


def refine(frame, gray, pred, screen, pyramid=False):
    fitted, score = aperture(gray, pred)
    if screen and (fitted is None or score < 0.72):
        # Colored subpixels often carry contrast lost in luma. Use a
        # coherent transition along all four sides, never interior features.
        for channel in cv.split(frame):
            alt, s = aperture(channel, pred)
            if s > score and rim(frame, alt, True)[0] > 0.68:
                fitted, score = alt, s
    if pyramid and screen and (fitted is None or score < 0.75):
        # A coarse localization is only a proposal. Recheck native pixels
        # and insist on a continuous high-contrast physical trim.
        span = np.linalg.norm(np.roll(pred, 1, axis=0) - pred, axis=1).min()
        for scale in (2, 3, 4, 6):
            if span / scale < 42:
                break
            small = cv.resize(
                frame, None, fx=1 / scale, fy=1 / scale, interpolation=cv.INTER_AREA
            )
            coarse, s = refine(
                small,
                cv.cvtColor(small, cv.COLOR_BGR2GRAY),
                (pred + 0.5) / scale - 0.5,
                True,
            )
            if coarse is None or s < 0.7:
                continue
            fine, confidence = refine(frame, gray, (coarse + 0.5) * scale - 0.5, True)
            if (
                fine is not None
                and confidence >= 0.72
                and rim(frame, fine, True)[0] > 0.83
            ):
                return fine, confidence
    return fitted, score


def corroborated(gray, q, other, options, screen):
    """Match a displaced detection by bidirectional exterior landmarks."""
    if not options:
        return False
    target = cv.cvtColor(other, cv.COLOR_BGR2GRAY)
    found = locate((gray, q, landmarks(gray, q)), target)
    if found is None:
        return False
    predicted, stats = found
    if stats[0] < 10 or stats[1] < 0.7 or stats[2] > 0.8:
        return False
    for candidate in options:
        if overlap(predicted, candidate.q) < 0.8:
            continue
        fitted, score = refine(other, target, predicted, screen)
        if fitted is None or score < 0.72 or rim(other, fitted, screen)[0] < 0.86:
            continue
        back = locate((target, fitted, landmarks(target, fitted)), gray)
        if back is not None and np.linalg.norm(back[0] - q, axis=1).max() < 3:
            return True
    return False


def discover_sequence(src, n, mode, out):
    ids = np.unique(np.linspace(0, n - 1, min(n, 5)).round().astype(int))
    cap = cv.VideoCapture(str(src))
    frames = []
    try:
        for i in ids:
            cap.set(cv.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Incomplete discovery sample")
            frames.append(frame)
    finally:
        cap.release()
    screen = mode == "screen"
    observations = []
    masks = []
    for frame, labels in zip(frames, segment(frames)):
        label = cv.resize(labels[1], frame.shape[1::-1], interpolation=0).astype(
            "uint8"
        )
        masks.append(np.isin(label, SCREEN if screen else SIGN))
        options = []
        for c in sorted(panels(frame, label, mode), key=lambda c: -c.score):
            if any(overlap(c.q, t.q) > 0.78 for t in options):
                continue
            options.append(c)
            if len(options) == 8:
                break
        observations.append(options)
    records = []
    ranked = []
    for j, options in enumerate(observations):
        gray = cv.cvtColor(frames[j], cv.COLOR_BGR2GRAY)
        for c in options:
            q, s = refine(frames[j], gray, c.q, screen)
            if q is None:
                q = c.q
            support = sum(
                any(overlap(q, t.q) > 0.55 for t in group) for group in observations
            )
            edge, end = rim(frames[j], q, screen, close=True)
            moved = False
            if support == 1 and s >= 0.55 and edge >= 0.86 and end >= 0.5:
                moved = any(
                    corroborated(gray, q, frames[k], group, screen)
                    for k, group in enumerate(observations)
                    if k != j and not any(overlap(q, t.q) > 0.55 for t in group)
                )
                support += int(moved)
            records.append(
                {
                    "frame": int(ids[j]),
                    "q": q.tolist(),
                    "votes": support,
                    "motion_vote": moved,
                    "edge": edge,
                    "end": end,
                    "fit": s,
                }
            )
            if support < 2 or s < 0.55 or edge < 0.86 or end < 0.5:
                continue
            # A local corner match alone is insufficient evidence of camera motion.
            anchors = landmarks(gray, q)
            if anchors is None or len(anchors) < 6:
                continue
            c.q = q
            ranked.append((c.score + 0.055 * support + 0.16 * s + 0.08 * end, j, c))
    _, j, chosen = max(ranked, key=lambda x: x[0], default=(0, 0, None))
    (out / "discovery.json").write_text(
        json.dumps({"reference": int(ids[j]), "samples": records})
    )
    diagnostic(
        out,
        frames[j],
        masks[j],
        [c.q for c in observations[j]],
        chosen.q if chosen else None,
        {} if chosen else {"No repeated complete perimeter": 1},
        cv.connectedComponents(np.uint8(masks[j]))[0] - 1,
    )
    return chosen, frames[j], int(ids[j])


def sequence(src, n, index):
    """Bound reverse decoding to a short GOP-sized block."""
    cap = cv.VideoCapture(str(src))
    try:
        for start in range(index, -1, -16):
            a = max(0, start - 15)
            cap.set(1, a)
            batch = []
            for i in range(a, start + 1):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError("Incomplete reverse track")
                batch.append((i, frame))
            yield from reversed(batch)
        cap.set(1, index + 1)
        for i in range(index + 1, n):
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Incomplete forward track")
            yield i, frame
    finally:
        cap.release()


def verify_shape(qs):
    """Reject when an edge collapses independently of overall camera scale.

    A conservative veto on completed tracks. Large genuine out-of-plane
    rotations may also require abstention without independent depth evidence.
    """
    lengths = np.linalg.norm(np.roll(qs, -1, axis=1) - qs, axis=2)
    if not np.isfinite(lengths).all() or lengths.min() < 1:
        raise ValueError("Degenerate replacement track")
    relative = lengths / np.median(lengths, axis=0)
    scale = np.median(relative, axis=1, keepdims=True)
    error = np.max(abs(relative / scale - 1), axis=1)
    bad = np.flatnonzero(error > 0.08)
    if len(bad):
        raise ValueError(f"Ambiguous surface shape at frame {bad[0]}")


def track(src, choice, ref, index, n, progress):
    q = choice.q
    gray = cv.cvtColor(ref, cv.COLOR_BGR2GRAY)
    root = (gray, q, landmarks(gray, q))
    screen = choice.mode == "screen"
    measured = np.empty((n, 4, 2), "f")
    predicted = np.empty_like(measured)
    confidence = np.empty(n)
    quality = np.empty((n, 3))
    recovered = []
    key = None
    neighbor = None
    for step, (i, frame) in enumerate(sequence(src, n, index)):
        if i == index + 1:
            key = None
            neighbor = None
        if step % 4 == 0:
            progress("Verifying exterior anchors and physical edges", step, n)
        cur = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        for fallback, base in enumerate((root, key, neighbor)):
            if base is None:
                continue
            found = locate(base, cur)
            if found is None:
                continue
            pred, stats = found
            fitted, s = refine(frame, cur, pred, screen, pyramid=True)
            if fitted is None:
                continue
            if fallback and (s < 0.72 or stats[1] < 0.65 or stats[2] > 0.85):
                continue
            if np.any(fitted < 1) or np.any(fitted >= np.array(cur.shape[::-1]) - 1):
                continue
            edge, end = rim(frame, fitted, screen)
            if edge < 0.58 or (not screen and (edge < 0.78 or end < 0.32)):
                continue
            if fallback == 2 and (
                edge < 0.93
                or end < 0.7
                or s < 0.8
                or stats[1] < 0.8
                or abs(fitted - pred).max() > 12
            ):
                continue
            if fallback:
                recovered.append(i)
            elif (
                s > 0.78
                and stats[1] > 0.7
                and stats[2] < 0.65
                and (key is None or step % 3 == 0)
            ):
                key = (cur, fitted, landmarks(cur, fitted))
            neighbor = None
            if (
                screen
                and edge > 0.93
                and end > 0.7
                and s > 0.8
                and cv.contourArea(fitted) > 0.15 * gray.size
            ):
                # Every local update must independently reacquire the entire
                # aperture. Do not propagate an unobserved edge by flow alone.
                neighbor = (cur, fitted, landmarks(cur, fitted))
            measured[i], predicted[i], quality[i], confidence[i] = (
                fitted,
                pred,
                stats,
                s * stats[1],
            )
            break
        else:
            raise ValueError(
                f"Unverified exterior motion or physical perimeter at frame {i}"
            )
    qs, locked = stabilize(measured, predicted, confidence)
    verify_shape(qs)
    matrices = np.array([cv.getPerspectiveTransform(qs[index], t) for t in qs])
    return (
        matrices,
        quality,
        qs,
        {
            "reference": index,
            "locked": bool(locked),
            "recoveries": recovered,
            "confidence": round(float(np.median(confidence)), 3),
        },
    )


def screen_mask(people, inside, patch=None):
    """Only restore people whose segmentation continues well outside the display."""
    count, labels = cv.connectedComponents(np.uint8(people > 0.32))
    outside = cv.dilate(inside, np.ones((9, 9), np.uint8)) == 0
    support = np.bincount(labels[outside & (people > 0.66)], minlength=count)
    support[0] = 0
    protected = np.clip((people - 0.32) * 4, 0, 1) * (support[labels] >= 40)
    if patch is None:
        return protected
    # At a boundary, limit uncertain soft segmentation to colours
    # consistent with the high-confidence foreground on the outside.
    seeds = np.uint8((protected > 0.95) & (inside == 0))
    if not seeds.any():
        return protected
    dist, ids = cv.distanceTransformWithLabels(
        1 - seeds, cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL
    )
    lut = np.zeros((int(ids.max()) + 1, 3), np.float32)
    lut[ids[seeds > 0]] = patch[seeds > 0]
    mismatch = abs(patch - lut[ids]).max(2)
    near = (inside > 0) & (dist <= 9)
    protected[near & (mismatch > 65) & (people < 0.88)] = 0
    return protected
