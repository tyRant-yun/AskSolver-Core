"""Device metrics for the exact P1-W implementation, outside all wall benchmarks."""

import argparse
from functools import partial
import os
from pathlib import Path

from device_probe import MODES, run, export, derive
from measure import safe_home
from menus import table
from runner import worker
from spot import DEV, HERE, check, read
from wide import EV_KEYS, build
from wide_probe_worker import identity


def verify(folder, dest, baseline, proof, reference):
    """Check every instrumented policy and the independent per-round byte counts."""
    lib = read(proof / "proof.json")["library"]
    packed = identity(baseline["buildSha256"], lib["ptx"])
    derive(folder, dest, baseline, backend_hash=packed)
    h = lib["host"][0]
    diff = h["original"] - h["packed"]
    for mode, n in MODES.items():
        a, b = [read(p / (mode + ".json")) for p in (reference / "evidence", folder)]
        ag, bg = (q["receipt"]["gpu"] for q in (a, b))
        check(
            a["libraries"] == b["libraries"]
            and a["banks"]["banks"] == b["banks"]["banks"]
            and a["banks"]["strategySha256"] == b["banks"]["strategySha256"]
            and ag["rounds"] == bg["rounds"] == n
            and all(ag[k] == bg[k] for k in EV_KEYS)
            and all(abs(a["audit"][k] - b["audit"][k]) < 1e-10 for k in EV_KEYS)
            and ag["h2d"] - bg["h2d"] == diff > 0
            and ag["owned"] - bg["owned"] > diff
            and a["receipt"]["inputSha256"] == b["receipt"]["inputSha256"],
            "mismatched diagnostics",
        )
    rows = []
    for tag, src in (("tile", reference / "tables"), ("wide", dest)):
        data = read(src / "diagnostic.json")
        k, p = data["activity"], data["PM"]
        n = MODES["dram"]
        rows.append(
            dict(
                backend=tag,
                measured_kernel_rounds=k["measured"],
                graph_ms=k["graph_ms"],
                busy_ms=k["kernel_ms"],
                gap_ms=k["gap_ms"],
                kernels=k["kernels_per_round"],
                rows=k["showdowns_per_round"],
                showdown_ms=k["showdown_ms"],
                other_ms=k["summed_ms"] - k["showdown_ms"],
                pm_rounds=n,
                read_GB=p["read_bytes"] / 1e9 / n,
                write_GB=p["write_bytes"] / 1e9 / n,
                total_GB=(p["read_bytes"] + p["write_bytes"]) / 1e9 / n,
                avg_GB_s=p["GB_s"],
                coverage_pct=p["coverage_pct"],
            )
        )
    a, b = rows
    check(
        a["rows"] == b["rows"]
        and a["kernels"] > b["kernels"]
        and a["measured_kernel_rounds"] == b["measured_kernel_rounds"],
        "unmatched kernel counts",
    )
    table(dest / "per_round.csv", rows)
    print("P1-W device probes match by input, checkpoint and full strategy digest.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    actions = ap.add_subparsers(dest="action", required=True)
    p = actions.add_parser("run")
    p.add_argument("home", type=safe_home)
    p.add_argument("source", type=Path)
    p.add_argument("wide_run", type=safe_home)
    p = actions.add_parser("export")
    p.add_argument("home", type=safe_home)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--results",
        type=Path,
        default=HERE / "results",
        help="P1 results root containing evidence, wide and device",
    )
    opts = ap.parse_args()
    if opts.action == "run":
        lib = build(opts.source)
        original = read(opts.wide_run / "proof.json")
        check(
            original["library"] == lib
            and len(original["tests"]) == 2
            and (opts.wide_run / "deep.json").is_file(),
            "need verified P1-W pair",
        )
        invoke = partial(
            worker,
            script=HERE / "wide_probe_worker.py",
            process_env=dict(os.environ, P1_WIDE_DIGEST=lib["ptx"]),
        )
        opts.home.mkdir(exist_ok=False, parents=True)
        for mode in MODES:
            run(opts.home, opts.source, mode, invoke)
    else:
        from verify_pair import verify as main_study

        first = main_study(opts.results / "evidence", [DEV])[DEV][1]["fixed/final"][
            "receipt"
        ]
        export(opts.home, opts.out / "evidence")
        verify(
            opts.out / "evidence",
            opts.out / "tables",
            first,
            opts.results / "wide/evidence",
            opts.results / "device",
        )


if __name__ == "__main__":
    main()
