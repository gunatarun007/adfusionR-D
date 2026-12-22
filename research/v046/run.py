"""Run strict automatic modes from the repository root on the frozen inputs."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[3] / "outputs/v046"
data = json.loads(Path(__file__).with_name("frozen.json").read_text())
out = root / "rerun"
out.mkdir()
for k, x in data.items():
    f = root / "held" / k / "motion_original.mp4"
    video = f.read_bytes()
    if hashlib.sha256(video).hexdigest() != x["sha256"]:
        raise ValueError(f"Input changed for {k}")
    (out / k).mkdir()
    (out / k / f.name).write_bytes(video)
(out / "sources.json").write_text(json.dumps(data))
subprocess.run(
    [sys.executable, "benchmark_beyond.py", "held"],
    env={**os.environ, "ADFUSION_BENCHMARK_ROOT": str(out)},
    check=True,
)
