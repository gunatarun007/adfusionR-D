"""Run frozen regression or held-out clips via the production Playground worker."""

import hashlib
import json
import shutil
from pathlib import Path

root = Path("../outputs/v045")
root.mkdir(exist_ok=True)
frozen = Path("research/v044/frozen.json")
records = json.loads(frozen.read_text())
for k, x in records.items():
    p = root / k
    p.mkdir(exist_ok=True)
    file = p / "motion_original.mp4"
    if not file.exists():
        shutil.copy(Path("../outputs/v044") / k / file.name, file)
if Path("research/v045/held.json").exists():
    records.update(json.loads(Path("research/v045/held.json").read_text()))
for k, x in records.items():
    assert (
        hashlib.sha256((root / k / "motion_original.mp4").read_bytes()).hexdigest()
        == x["sha256"]
    )
(root / "sources.json").write_text(json.dumps(records, indent=2))
exec(  # noqa: S102 - use the versioned local benchmark with an isolated output root
    Path("benchmark_beyond.py").read_text().replace("../outputs/v04", "../outputs/v045")
)
