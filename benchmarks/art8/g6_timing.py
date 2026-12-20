"""Single-GPU ART8 ABBA fixed-work probes. A/B > 1 means B is faster.

Run four consecutive batches in the same spot order. Reuse bench's timer
(training plus checks) and Watch samples. Keep the raw directories local.
A probe never establishes time to quality or independent correctness.
"""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import geometric_mean

import bench
from fixture import KEYS, require

ORDER = ("a1", "b1", "b2", "a2")
BASE = bench.BASE + bench.G2 + ("g3_scan", "g3_terminal") + bench.G4 + ("g5_reach",)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="new local directory")
    p.add_argument("--candidate", nargs="+", required=True,
                   choices=[k for k in bench.CANDIDATES if k.startswith("g6_")])
    p.add_argument("--spots", nargs="+", choices=KEYS, default=["3BP1", "BIG2", "SRP1"])
    p.add_argument("--probe", type=int, default=25)
    p.add_argument("--pack", type=Path)
    p.add_argument("--nvrtc", type=Path)
    args = p.parse_args(argv)
    if len(set(args.candidate)) != len(args.candidate):
        p.error("duplicate candidate")
    return args


def batches(args):
    common = ["--probe", str(args.probe), "--spots", *args.spots]
    for name in ("pack", "nvrtc"):
        path = getattr(args, name)
        if path is not None:
            common.extend(["--" + name, str(path)])
    jobs = {}
    for label in ORDER:
        features = BASE + (tuple(args.candidate) if label.startswith("b") else ())
        if "g6_fp32" in features:
            features = tuple(k for k in features if k != "compact")
        flags = ["--" + key.replace("_", "-") for key in features]
        jobs[label] = bench.parse([str(args.output / label), *common, *flags])
    return jobs


def compare(rows, args, spot):
    """Require four complete probes. Never discard slow runs or pool partial pairs."""
    for label, row in rows.items():
        require(row.get("status") == "probe", label + " incomplete")
        require(row["spot"] == spot, label + " spot mismatch")
        expected = set(BASE) | (set(args.candidate) if label.startswith("b") else set())
        if "g6_fp32" in expected:
            expected.discard("compact")
        require(set(row["features"]) == expected, label + " features")
        require([v["it"] for v in row["curve"]] == list(range(25, args.probe + 1, 25)),
                label + " rounds")
        require(isfinite(row["elapsed"]) and row["elapsed"] > 0 and
                row["elapsed"] == row["curve"][-1]["solve"], label + " elapsed")
        for key in ("game_sha256", "pack_sha256", "algorithm", "gpu", "driver_api"):
            require(row[key] == rows["a1"][key], label + " drift: " + key)
    for arm in ("a", "b"):
        require(rows[arm + "1"]["build"] == rows[arm + "2"]["build"], arm + " build drift")

    a1, b1, b2, a2 = [rows[label]["elapsed"] for label in ORDER]
    return dict(a2_over_a1=a2/a1, b2_over_b1=b2/b1, a1_over_b1=a1/b1, a2_over_b2=a2/b2,
                geomean_a_over_b=geometric_mean((a1/b1, a2/b2)))


def run(args):
    jobs = batches(args)  # Validate both configurations before creating any output.
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(order=ORDER, probe=args.probe, baseline=BASE, candidate=args.candidate,
                  batches={}, spots={}, geomean_a_over_b=None)
    for label, job in jobs.items():
        if (args.output / "STOP").exists():
            break
        print("Batch", label, flush=True)
        report["batches"][label] = bench.run(job)
        if (job.output / "STOP").exists():
            break

    complete = len(report["batches"]) == len(ORDER) and not any(report["batches"].values())
    for spot in args.spots:
        rows = {}
        info = report["spots"][spot] = {"runs": {}}
        for label, job in jobs.items():
            path = job.output / (spot + ".json")
            row = rows[label] = json.loads(path.read_text("utf8")) if path.exists() else {}
            info["runs"][label] = dict(status=row.get("status", "missing"),
                                       seconds=row.get("elapsed"),
                                       peak_temp=row.get("memory", {}).get("peak_temp"))
        try:
            info["ratios"] = compare(rows, args, spot)
        except (KeyError, ValueError, TypeError) as exc:
            complete = False
            info["invalid"] = str(exc)
        print(spot, info["ratios"] if "ratios" in info else info["invalid"], flush=True)
    if complete:
        report["geomean_a_over_b"] = geometric_mean(
            s["ratios"]["geomean_a_over_b"] for s in report["spots"].values())
    (args.output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print("Overall A/B geometric mean", report["geomean_a_over_b"], flush=True)
    return int(not complete)


if __name__ == "__main__":
    raise SystemExit(run(parse()))
