"""Post-study device probes. Never import this module from the paid search."""

import argparse
import gzip
from pathlib import Path
import shutil
import sys

from device_worker import MODES, PROF, identity
from evidence import collect, safe_json
from flow import checked
from measure import safe_home
from spot import CAP, DEV, FIXED, HERE, ROOT, check, digest, profile, read, reference
from menus import table, write
from protocol import schedule
from runner import solve, validate, worker
from seal import record, verify as verify_banks
from verify_pair import check_receipt

sys.path.append(str(PROF))
from kernels import activities, bandwidth, transfers  # noqa: E402
from ledger import totals  # noqa: E402

FILES = {"kernels": ("activity", "transfers"), "dram": ("dram",), "events": ()}
LIBS = ("activity.dll", "bandwidth.dll", "nvidia/cuda_cupti/bin/cupti64_2025.2.1.dll")


def measured(args, receipt, timeout=120):
    return worker(args, receipt, timeout, script=HERE / "device_worker.py")


def run(home, ref, mode, worker_call=measured):
    spot, _ = reference(ref, DEV)
    chosen = profile(FIXED)
    dest = home / mode
    sched = schedule(MODES[mode])
    check(shutil.disk_usage(ROOT).free > 5 * (1 << 30), "local scratch")
    libs = {
        k: digest(ROOT / "target/profile-tools" / k) for k in LIBS if mode != "events"
    }
    _, _, status = solve(
        dest,
        spot,
        chosen,
        sched,
        exploratory=True,
        workers=4,
        cap=CAP,
        timeout=180,
        cancel=home / "STOP",
        call_worker=worker_call,
    )
    validate(dest, spot, chosen, sched, exploratory=True)
    flow = {}
    note = record(dest, read_metadata=checked(flow, True))
    check(flow["passed"], "flow")
    write(dest / "flow.json", flow)
    write(dest / "libraries.json", libs)
    print(
        mode,
        "seconds",
        round(status["end_to_end_s"], 3),
        "strategy",
        note["strategySha256"],
        flush=True,
    )


def export(home, out):
    out.mkdir(parents=True, exist_ok=False)
    devices = set()
    for mode in MODES:
        folder = home / mode
        item = collect(folder, out, mode, devices)
        item["timeline"] = read(folder / "timeline.json")
        item["libraries"] = read(folder / "libraries.json")
        safe_json(item)
        write(out / (mode + ".json"), item)
        for name in FILES[mode]:
            src = folder / (name + ".csv")
            # The job label "dram" already names its residency trace.
            output = "dram-counters" if name == "dram" else name
            with (
                src.open("rb") as srcfp,
                (out / (output + ".csv.gz")).open("xb") as dst,
            ):
                with gzip.GzipFile(filename="", mode="wb", mtime=0, fileobj=dst) as fp:
                    shutil.copyfileobj(srcfp, fp)
    check(len(devices) == 1, "mixed GPU probes")
    write(out / "index.json", {p.name: digest(p) for p in sorted(out.iterdir())})


def previous(old, raw):
    """Historical diagnostic only. The interrupted DRAM trace is never scored."""
    rejected = read(old / "rejected-receipt.json")
    check(
        not rejected["ok"]
        and rejected["code"] == "rejected"
        and "WDDM residency" in rejected["message"],
        "missing profiler rejection",
    )
    for mode in ("events", "kernels"):
        first = read(old / (mode + ".json"))
        current = read(raw / (mode + ".json"))
        safe_json(first)
        check_receipt(old, first)
        verify_banks(first["banks"], first["status"])
        check(
            first["flow"]["passed"]
            and first["banks"]["strategySha256"] == current["banks"]["strategySha256"]
            and first["receipt"]["inputSha256"] == current["receipt"]["inputSha256"]
            and first["receipt"]["buildSha256"] != current["receipt"]["buildSha256"],
            "previous diagnostic mismatch",
        )
        if mode == "kernels":
            window, _ = activities(
                old / "activity.csv.gz", first["timeline"], discard=2
            )
            check(window == read(old / "window.json"), "previous CUPTI window")
    print("Previous complete probes agree. Rejected in-process DRAM samples excluded.")


def derive(raw, out, baseline, *, backend_hash=None):
    index = read(raw / "index.json")
    check(
        index
        == {p.name: digest(p) for p in sorted(raw.iterdir()) if p.name != "index.json"},
        "probe changed",
    )
    out.mkdir(parents=True, exist_ok=False)
    ledger = []
    strategies = {}
    probe = {}
    for mode, rounds in MODES.items():
        item = read(raw / (mode + ".json"))
        safe_json(item)
        r, t, s = item["receipt"], item["timeline"], item["status"]
        check_receipt(raw, item)
        verify_banks(item["banks"], s)
        check(
            item["label"] == mode
            and item["flow"]["passed"]
            and r["buildSha256"]
            == identity(backend_hash or baseline["buildSha256"], mode)
            and r["inputSha256"] == baseline["inputSha256"]
            and r["algorithm"] == baseline["algorithm"]
            and r["device"]["name"] == baseline["device"]["name"]
            and s["iterations"] == rounds
            and s["exploratory"]
            and s["schedule"] == schedule(rounds)
            and r["publicNodes"] == baseline["publicNodes"]
            and r["fp32TableBytes"] == baseline["fp32TableBytes"]
            and len(t["evaluation"]) == 1,
            "incorrect probe or P1 input",
        )
        strategy = item["banks"]["strategySha256"]
        check(
            strategies.setdefault(rounds, strategy) == strategy,
            "instrumentation mismatch",
        )
        matches = [q for q in baseline["schedule"]["curve"] if q["rounds"] == rounds]
        for q in matches:
            check(
                all(q[k] == r["gpu"][k] for k in ("bb_br", "sb_br", "bb_ev", "sb_ev")),
                "original curve changed",
            )
        job = dict(item, policyDigests=item["banks"])
        ledger.append(dict(mode=mode, prefix_checked=bool(matches), **totals(job, t)))
        if mode == "kernels":
            head, detail = activities(raw / "activity.csv.gz", t, discard=2)
            probe["activity"] = head
            probe["copies"] = transfers(raw / "transfers.csv.gz", r)
            table(out / "kernels.csv", detail)
        elif mode == "dram":
            probe["PM"] = bandwidth(raw / "dram-counters.csv.gz")
            check(
                0.95 < probe["PM"]["sampled_s"] / t["seconds"]["training"] < 1.05,
                "PM coverage vs training",
            )
    table(out / "ledger.csv", ledger)
    write(out / "diagnostic.json", probe)
    print("Independent timing, CUPTI kernel activities and DRAM counters verified.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("home", type=safe_home)
    p.add_argument("reference", type=Path)
    p.add_argument("--mode", choices=list(MODES))
    p = sub.add_parser("export")
    p.add_argument("home", type=safe_home)
    p.add_argument("out", type=Path)
    p.add_argument("--main", type=Path, default=HERE / "results/evidence")
    a = ap.parse_args()
    if a.cmd == "run":
        for mode in [a.mode] if a.mode else MODES:
            run(a.home, a.reference, mode)
    else:
        from verify_pair import verify

        first = verify(a.main, [DEV])[DEV][1]["fixed/final"]["receipt"]
        export(a.home, a.out / "evidence")
        derive(a.out / "evidence", a.out / "tables", first)
