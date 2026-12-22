import json
import os
import subprocess as sp
import sys
import time
from pathlib import Path

import psutil

sys.path.insert(0, ".")
from playground.media import metadata

root = Path(os.environ.get("ADFUSION_BENCHMARK_ROOT", "../outputs/v04"))
for k, d in json.loads((root / "sources.json").read_text()).items():
    if d["split"] != sys.argv[1] or len(sys.argv) > 2 and k not in sys.argv[2:]:
        continue
    folder = root / k
    info = metadata(folder / "motion_original.mp4")
    (folder / "source.json").write_text(json.dumps(info))
    (folder / "mode.txt").write_text(d["mode"])
    start = time.monotonic()
    peak = 0
    gpu = 0
    with (folder / "log.txt").open("w") as f:
        proc = sp.Popen(
            [sys.executable, "-m", "playground.worker", str(folder)], stdout=f, stderr=f
        )
        while proc.poll() is None:
            try:
                a = psutil.Process(proc.pid)
                peak = max(
                    peak,
                    sum(b.memory_info().rss for b in [a] + a.children(recursive=True))
                    / 1e6,
                )
                gpu = max(
                    gpu,
                    int(
                        sp.check_output(
                            [
                                "nvidia-smi",
                                "--query-gpu=memory.used",
                                "--format=csv,noheader,nounits",
                            ],
                            stderr=sp.DEVNULL,
                        ).splitlines()[0]
                    ),
                )
            except (
                psutil.Error,
                OSError,
                sp.SubprocessError,
                ValueError,
                IndexError,
            ) as error:
                print("Resource sample unavailable", error, file=sys.stderr)
            time.sleep(0.22)
    lines = (folder / "log.txt").read_text().splitlines()
    events = [json.loads(x[6:]) for x in lines if x.startswith("EVENT ")]
    rec = (
        events[-1]
        if events and "state" in events[-1]
        else {"state": "failed", "reason": str(lines[-2:])}
    )
    rec.update(
        rss_mb=round(peak), device_mib=gpu, elapsed=round(time.monotonic() - start, 2)
    )
    (folder / "result.json").write_text(json.dumps(rec))
    print(k, rec["state"], rec.get("reason", ""), flush=True)
