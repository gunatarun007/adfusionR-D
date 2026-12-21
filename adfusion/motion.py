"""Two-pass, zero-network compositing for distant planar walls."""

import argparse
import json
import shutil
import subprocess as sp
import time
from fractions import Fraction
from functools import partial
from pathlib import Path

import cv2 as cv
import imageio_ffmpeg as ff
import numpy as np
import psutil

from .motion_tracking import track
from .refinement import blend, layers
from .render import encoder
from .wall import choose, mosaic


def matte(frame, base):
    diff = cv.absdiff(cv.GaussianBlur(frame, (5, 5), 1), base).max(2)
    seed = cv.morphologyEx(
        np.uint8(diff > 12), cv.MORPH_CLOSE, np.ones((9, 9), "uint8")
    )
    blobs, _ = cv.findContours(seed, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(seed)
    cv.drawContours(mask, [b for b in blobs if cv.contourArea(b) > 48], -1, 1, -1)
    return cv.GaussianBlur(mask.astype("float32"), (7, 7), 1.25)


def process(src, artfile, out, model="projective", person_model=None):
    start = time.perf_counter()
    hybrid = None
    if person_model is not None:
        if model != "robust":
            raise ValueError("Person masking requires robust mode")
        from .human import Hybrid

        hybrid = Hybrid(person_model)
    cv.setNumThreads(4)
    out.mkdir(parents=True, exist_ok=True)
    if src.resolve() in [
        (out / f"motion_{suffix}.mp4").resolve()
        for suffix in (
            "adfusion_output",
            "segmentation_preview",
            "tracking_preview",
            "comparison",
        )
    ]:
        raise ValueError("Output would overwrite source")
    v = cv.VideoCapture(str(src))
    W, H, N = [int(v.get(i)) for i in (3, 4, 7)]
    if N < 2 or W * 9 != H * 16 or W < 944 or W % 2 or H % 2 or v.get(5) <= 0:
        raise ValueError("Expected 16:9 CFR clip with even dimensions")
    rate = str(Fraction(v.get(5)).limit_denominator(100000))
    art = cv.imread(str(artfile))
    if art is None:
        raise ValueError("Unreadable artwork")
    method = model
    if model == "robust":
        from .robust import register, screen

        (matrices, quality, support, recovered), method = register(src)
    else:
        matrices, quality, support, recovered = track(src, model)
    base, wall, loss, edges = mosaic(src, matrices)
    if model == "robust":
        wall = screen(base, wall, loss)
    q, quads, rank = choose(
        wall,
        loss,
        edges,
        art.shape[1] / art.shape[0],
        matrices,
        robust=model == "robust",
    )
    scale = W / 944
    quads *= scale
    raw_quads = quads.copy()
    temporal = model == "robust"
    if temporal:
        from .temporal import Print, refine

        quads = refine(src, quads, matrices, quality, scale)
        printer = Print(art, quads)
    # Preserve genuine acceleration. Reject trajectories with implausible impulses.
    if N < 3 or src.suffix.lower() != ".mp4":
        raise ValueError("Expected MP4 with at least three frames")
    mid = (quads[2:] + quads[:-2]) * 0.5
    deviation = np.linalg.norm(quads[1:-1] - mid, axis=2).mean(1)
    if np.max(np.linalg.norm(np.diff(quads, axis=0), axis=2)) > W * 0.1:
        raise ValueError("Large jump")
    if deviation.max() > 35:
        raise ValueError("Unstable reference fit")
    print("Selected", q.tolist(), rank, flush=True)
    file = out / "motion_original.mp4"
    if src.resolve() != file.resolve():
        shutil.copyfile(src, file)
    writers = {}
    coverage = []
    outside = protected = 0
    try:
        for name in ("adfusion_output", "tracking_preview", "segmentation_preview"):
            size = (W, H) if name == "adfusion_output" else (960, 540)
            writers[name] = encoder(
                out / ("motion_" + name + ".mp4"),
                size,
                rate,
                src,
                crf=9 if temporal and name == "adfusion_output" else 15,
            )
        for i, (M, quad) in enumerate(zip(matrices, quads, strict=True)):
            ok, orig = v.read()
            if not ok:
                raise ValueError("Video decode failed")
            x, y = np.int32(quad.min(0)) - 12
            u, z = np.int32(quad.max(0)) + 13
            roi = np.s_[y:z, x:u]
            frame = orig.copy()
            patch = frame[roi]
            warp = np.array([[scale, 0, -x], [0, scale, -y], [0, 0, 1]]) @ M
            b = cv.warpPerspective(
                base, warp, (u - x, z - y), borderMode=cv.BORDER_REPLICATE
            )
            if temporal:
                left, right = max(i - 1, 0), min(i + 1, N - 1)
                velocity = (quads[right] - quads[left]).mean(0) / (right - left)

                refine_mask = (
                    partial(hybrid.apply, orig, (x, y), quad) if hybrid else None
                )
                patch[:], alpha, opacity = printer.render(
                    patch, b, quad - np.float32([x, y]), velocity, matte, refine_mask
                )
            else:
                alpha = matte(patch, b)
                paper = np.clip(b.astype("float32") * 1.36, 0, 242)
                layer = layers(art, quad - np.float32([x, y]), paper)
                # Match finite exposure during faster pans, without filtering positions.
                delta = (quads[min(i + 1, N - 1)] - quads[max(0, i - 1)]).mean(0) / 2
                if np.linalg.norm(delta) > 2:
                    kernel = np.zeros((9, 9), np.float32)
                    dx, dy = np.rint(delta * 0.21).astype(int)
                    dx, dy = np.clip([dx, dy], -4, 4)
                    cv.line(kernel, (4 - dx, 4 - dy), (4 + dx, 4 + dy), 1, 1)
                    layer = tuple(
                        cv.filter2D(part, -1, kernel / kernel.sum()) for part in layer
                    )
                opacity = layer[1]
                patch[:] = blend(patch, b, layer, alpha, False)
            coverage.append(float(np.sum(alpha * opacity) / opacity.sum()))
            d = cv.absdiff(frame, orig)
            protected += np.count_nonzero(d[roi][alpha == 1])
            d[roi] = 0
            outside += np.count_nonzero(d)
            writers["adfusion_output"].stdin.write(frame.tobytes())
            if i == N // 4:
                cv.imwrite(
                    str(out / "motion_before_after.png"), np.vstack([orig, frame])
                )
            preview = cv.resize(frame, (960, 540), interpolation=cv.INTER_AREA)
            cv.polylines(preview, [np.int32(quad * 960 / W)], True, (40, 235, 255), 2)
            for point in support[i][::4]:
                cv.circle(
                    preview, tuple(np.int32(point * 960 / 944)), 2, (90, 245, 110), -1
                )
            cv.putText(
                preview,
                f"{i:03}   {quality[i, 0]:.0f} inliers    RMS {quality[i, 2] * scale:.2f} px",
                (22, 514),
                0,
                0.65,
                (255, 255, 255),
                2,
            )
            writers["tracking_preview"].stdin.write(preview.tobytes())
            preview = cv.resize(orig, (944, 531))
            valid = (
                cv.warpPerspective(
                    wall.astype("uint8"), M, (944, 531), flags=cv.INTER_NEAREST
                )
                > 0
            )
            preview[valid] = preview[valid] * 0.64 + np.array([80, 222, 80]) * 0.36
            marked = np.zeros(orig.shape[:2], dtype=np.uint8)
            marked[roi][alpha > 0.5] = 255
            marked = cv.resize(marked, (944, 531), interpolation=cv.INTER_NEAREST)
            preview[marked > 0] = (40, 60, 255)
            cv.polylines(preview, [np.int32(quad / scale)], True, (50, 215, 255), 1)
            cv.putText(
                preview,
                "Green: likely wall    Red: foreground in edit area",
                (24, 506),
                0,
                0.65,
                (255, 255, 255),
                2,
            )
            writers["segmentation_preview"].stdin.write(
                cv.resize(preview, (960, 540)).tobytes()
            )
    finally:
        v.release()
        for p in writers.values():
            p.stdin.close()
        codes = [p.wait() for p in writers.values()]
        if any(codes):
            raise RuntimeError(codes)
    elapsed = time.perf_counter() - start
    sp.run(
        [
            ff.get_ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(file),
            "-i",
            str(out / "motion_adfusion_output.mp4"),
            "-filter_complex",
            "[0:v][1:v]hstack,scale=2560:720[v]",
            "-map",
            "[v]",
            "-map",
            "0:a?",
            "-c:a",
            "copy",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-preset",
            "veryfast",
            "-movflags",
            "+faststart",
            str(out / "motion_comparison.mp4"),
        ],
        check=True,
    )
    np.savez_compressed(
        out / "motion.npz",
        quads=quads,
        raw_quads=raw_quads,
        quality=quality,
        coverage=coverage,
        matrices=matrices,
    )
    data = {
        "model": model,
        "method": method,
        "person_calls": hybrid.calls if hybrid else 0,
        "person_active": hybrid.active if hybrid else 0,
        "frames": N,
        "rate": rate,
        "dimensions": [W, H],
        "ranking": rank,
        "reference_quad": quads[0].tolist(),
        "range_xy_px": np.ptp(quads.mean(1), axis=0).tolist(),
        "recovery_frames": recovered,
        "min_inliers": int(quality[:, 0].min()),
        "min_consensus": float(quality[:, 1].min()),
        "inlier_rmse_median_px": float(np.median(quality[:, 2]) * scale),
        "inlier_rmse_max_px": float(quality[:, 2].max() * scale),
        "peak_occlusion": max(coverage),
        "peak_frame": int(np.argmax(coverage)),
        "frames_above_1pct": sum(c > 0.01 for c in coverage),
        "outside_changed_channels": int(outside),
        "opaque_changed_channels": int(protected),
        "render_s": elapsed,
        "total_s": time.perf_counter() - start,
        "peak_python_MB": psutil.Process().memory_info().peak_wset / 1e6,
        "api_usd": 0,
    }
    (out / "metrics.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("src", "art", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument(
        "--model", choices=["projective", "similarity", "robust"], default="projective"
    )
    parser.add_argument("--person-model", type=Path)
    args = parser.parse_args()
    process(args.src, args.art, args.out, args.model, args.person_model)
