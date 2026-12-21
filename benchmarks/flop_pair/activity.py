"""Read device-wide utilization during one ongoing post-selection training job.
No PID, absolute time or GPU ID is written to the shareable record.
"""

import argparse
import csv
from pathlib import Path
import subprocess
from time import perf_counter as now

from spot import check, digest, read
from menus import table, write

FIELDS = (
    "utilization.gpu",
    "utilization.memory",
    "power.draw",
    "clocks.current.sm",
    "clocks.current.memory",
    "temperature.gpu",
    "memory.used",
)
NAMES = (
    "gpu_pct",
    "memory_active_pct",
    "watts",
    "sm_mhz",
    "memory_mhz",
    "temp_c",
    "used_MiB",
)


def capture(folder, out, seconds):
    spec = read(folder / "preflight.json")
    check(
        spec["ok"] and not (folder / "receipt.json").exists(),
        "need a currently running solve",
    )
    check(10 <= seconds <= 240, "capture length")
    out.mkdir(exist_ok=False, parents=True)
    rows = []
    start = now()
    proc = subprocess.Popen(
        [
            "nvidia-smi",
            "--query-gpu=" + ",".join(FIELDS),
            "--format=csv,noheader,nounits",
            "-l",
            "1",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        for line in proc.stdout:
            elapsed = now() - start
            if (folder / "receipt.json").exists():
                break
            values = [float(x) for x in next(csv.reader([line]))]
            rows.append(dict(offset_s=elapsed, **dict(zip(NAMES, values, strict=True))))
            if len(rows) >= seconds:
                break
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    check(len(rows) > 1, "insufficient samples")
    table(out / "activity.csv", rows)
    write(
        out / "sample.json",
        dict(
            input=spec["inputSha256"],
            samples=len(rows),
            seconds=now() - start,
            requested=seconds,
            query=list(FIELDS),
            cadence_s=1,
            sha256=digest(out / "activity.csv"),
            job=folder.name,
            board=folder.parent.parent.name,
            scope="device-wide post-selection spot sample",
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("job", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--samples", type=int, default=90)
    a = ap.parse_args()
    capture(a.job, a.out, a.samples)
