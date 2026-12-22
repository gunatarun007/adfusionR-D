"""Build reproducible motion controls using a local V0.4.2 monitor run."""

import subprocess as sp
import sys
from pathlib import Path

import cv2 as c
import imageio_ffmpeg as ff
import numpy as n

from measure_lock import physical


def generate(source, b):
    cap = c.VideoCapture(str(source / "motion_original.mp4"))
    prior = n.load(source / "motion.npz")["quads"]
    frames = [physical(cap.read()[1], quad) for quad in prior]
    q = n.median(frames, 0)
    cap.set(1, 0)
    im = cap.read()[1]
    cap.release()
    if im.shape[:2] != (540, 960):
        raise ValueError("Expected the 960 x 540 monitor clip")
    for k in ["playback", "pan", "zoom"]:
        d = b / k
        d.mkdir(exist_ok=True, parents=True)
        src = d / "motion_original.mp4"
        writer = sp.Popen(
            [
                ff.get_ffmpeg_exe(),
                "-v",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                "960x540",
                "-r",
                "25",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "13",
                str(src),
            ],
            stdin=sp.PIPE,
        )
        truth = []
        for i in range(75):
            t = i * 2 * n.pi / 75
            frame = im.copy()
            if k == "playback":
                tile = n.full((256, 460, 3), (50 + 2 * i, 170, 210 - i), n.uint8)
                c.circle(tile, (int(218 + 160 * n.sin(t)), 130), 60, (30, 60, 130), -1)
                c.putText(tile, str(i), (115, 150), 0, 2, (230, 240, 255), 4)
                m = c.getPerspectiveTransform(
                    n.float32([[0, 0], [459, 0], [459, 255], [0, 255]]), q
                )
                c.warpPerspective(
                    tile, m, (960, 540), frame, borderMode=c.BORDER_TRANSPARENT
                )
            M = n.eye(3)
            if k == "pan":
                M[:2, 2] = [16 * n.sin(t), 7 * n.sin(2 * t)]
            if k == "zoom":
                M[:2] = c.getRotationMatrix2D(
                    (480, 270), 2 * n.sin(t), 1 + 0.08 * (1 - n.cos(t)) / 2
                )
                M[2, 0] = 0.000032 * n.sin(t)
            frame = c.warpPerspective(frame, M, (960, 540), borderMode=c.BORDER_REFLECT)
            writer.stdin.write(frame.tobytes())
            truth.append(c.perspectiveTransform(q[None], M)[0])
        writer.stdin.close()
        assert writer.wait() == 0
        n.save(d / "truth.npy", truth)


if __name__ == "__main__":
    generate(Path(sys.argv[1]), Path(sys.argv[2]))
