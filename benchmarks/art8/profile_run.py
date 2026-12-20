"""Separate CUPTI probe. Never use this run's wall time as a score."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import bench
import activity
from fixture import require


def category(name):
    if name == "reduce_update":
        return "reduce+CFR"
    if "showdown" in name:
        return "showdown"
    if "propagate" in name or "forward_" in name or name.startswith("reach_") or name == "pruned_own":
        return "reach"
    if "update_" in name:
        return "CFR"
    if "reduce" in name:
        return "reduce"
    if "fold_" in name:
        return "fold"
    return "other"


def summarize(folder):
    receipt = json.loads((folder / "run/3BP1.json").read_text("utf8"))
    require(receipt["status"] == "probe" and receipt["final"]["rounds"] == 25, "expected probe")
    calls, duration = Counter(), Counter()
    with (folder / "activity.csv").open(encoding="utf8") as fp:
        for row in csv.DictReader(fp):
            if int(row["graph"]):
                calls[row["kernel"]] += 1
                duration[category(row["kernel"])] += int(row["end_ns"]) - int(row["start_ns"])
    require(calls.total() == receipt["train_jobs"] * 25, "incomplete training trace")
    return dict(calls=dict(calls), events_per_round=receipt["train_jobs"],
                category_ns=dict(duration),
                pct={k: round(v * 100 / duration.total(), 3) for k, v in duration.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--tools", type=Path, default=activity.TOOLS)
    for flag in bench.CANDIDATES:
        parser.add_argument("--" + flag.replace("_", "-"), action="store_true")
    parser.add_argument("--nvrtc", type=Path, default=bench.ROOT / "target/profile-nvrtc/nvidia/cuda_nvrtc/bin")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=False)
    activity.TOOLS = args.tools.resolve()
    activity.BIN = activity.TOOLS / "nvidia/cuda_cupti/bin"
    extra = ["--" + k.replace("_", "-") for k in bench.CANDIDATES if getattr(args, k)]
    probe = bench.parse([str(args.folder / "run"), "--river", "--iso", "--compact", *extra,
                         "--probe", "25", "--spots", "3BP1", "--nvrtc", str(args.nvrtc)])
    with activity.Trace(args.folder):
        require(bench.run(probe) == 0, "probe failed")
    report = json.dumps(summarize(args.folder), indent=2)
    print(report)
    (args.folder / "summary.json").write_text(report + "\n", encoding="utf8")
