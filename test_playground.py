"""Exercise actual FFprobe boundaries with locally encoded streams."""

import subprocess as sp
import tempfile
import unittest
from pathlib import Path

from playground.media import FF, PROBE, metadata


@unittest.skipUnless(PROBE.exists(), "Install playground dependencies first")
class PlaygroundInput(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "trial.mp4"

    def write(self, size, duration):
        sp.run(
            [
                FF,
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color=c=gray:s={size}:r=10:d={duration}",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                str(self.path),
            ],
            check=True,
        )

    def test_exactly_twenty(self):
        self.write("320x180", 20)
        with self.assertRaisesRegex(ValueError, "under 20"):
            metadata(self.path)

    def test_oversize(self):
        self.write("1282x720", 1)
        with self.assertRaisesRegex(ValueError, "720p"):
            metadata(self.path)

    def test_native_portrait(self):
        self.write("360x640", 1)
        info = metadata(self.path)
        self.assertEqual(
            (info["width"], info["height"], info["frames"]), (360, 640, 10)
        )
        self.assertFalse(info["audio"])

    def test_invalid(self):
        self.path.write_bytes(b"this is not video")
        with self.assertRaisesRegex(ValueError, "FFprobe"):
            metadata(self.path)
