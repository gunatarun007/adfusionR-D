import hashlib
import json
from pathlib import Path

r = Path("../outputs/v044")
data = json.load(open("research/v044/frozen.json"))
assert data == json.load(open(r / "sources.json"))
for k, x in data.items():
    assert (
        hashlib.sha256((r / k / "motion_original.mp4").read_bytes()).hexdigest()
        == x["sha256"]
    )
exec(
    Path("benchmark_beyond.py").read_text().replace("../outputs/v04", "../outputs/v044")
)
