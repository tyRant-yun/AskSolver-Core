"""ART8 v1: single-GPU benchmark. All candidate features require explicit flags."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import time
import traceback

from fixture import HERE, ROOT, WORKER, KEYS, PACK, configuration, read_pack, require
from backend import layout, make_engine, solver_class
from game import LIMIT, RESERVE, RUNTIME


BASE = ("river", "compact", "iso")
G2 = ("graph", "fusion", "prune", "g2_dcfr")
G3 = ("g3_scan", "g3_terminal", "g3_convergence")
G4 = ("g4_river", "g4_update", "g4_schedule")
G5 = ("g5_river", "g5_reach", "g5_conv")
G6 = ("g6_river", "g6_mem", "g6_fp32", "g6_align")
CANDIDATES = G2 + G3 + G4 + G5 + G6


def build_info(features):
    # Ignore report scripts and tests. CRLF checkouts use the same executable text.
    files = [HERE / name for name in (
        "backend.py", "baseline.cuh", "bench.py", "fixture.py", "games.json",
        "iso.cu", "iso.py", "replay.py", "river.cu", "state.py")]
    for key in features:
        if key in CANDIDATES:
            stem = "g2_" + key if key in ("graph", "fusion", "prune") else key
            files += [p for p in HERE.glob(stem + ".*") if p.suffix in (".py", ".cu")]
    files += list(WORKER.glob("*.py")) + list((WORKER / "kernels").glob("*.ptx"))
    files.extend([WORKER / "kernels/showdown_w2.cu", WORKER / "native.cpp",
                  HERE.parent / "profiling/w3_discount.py", HERE.parent / "sizing/response.cpp"])
    d = sha256()
    for p in sorted(files):
        data = p.read_bytes().replace(b"\r\n", b"\n")
        d.update(p.relative_to(ROOT).as_posix().encode() + b"\0" + sha256(data).digest())
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True)
    return dict(source_sha256=d.hexdigest(), commit=git.stdout.strip() or None,
                platform=platform.platform(), python=platform.python_version())


def solve(g, t, row, args, save):
    import math
    import audit
    from worker import device
    from monitor import Watch
    from driver import BudgetedDriver

    started = time.perf_counter()

    def poll():
        if (args.output / "STOP").exists():
            raise InterruptedError("STOP")
        if time.perf_counter() - started > 900:
            raise TimeoutError("900 second guard")

    with closing(Watch(poll)) as m, closing(BudgetedDriver()) as d:
        spec = device(d, m)
        available = min(LIMIT, m.rows[0][0] - RESERVE, d.free_at_start - RESERVE)
        row.update(gpu=spec["name"], driver_api=spec["driverApi"], budget_bytes=available - RUNTIME)
        if t.estimate + RUNTIME > available:
            row["status"] = "VRAM"
            return
        m.cap, m.limit = LIMIT, available - RUNTIME
        engine = make_engine(g, audit.Ranks(g), m, d, args, row)
        time.sleep(.25)
        m.check()
        m.baseline = m.stats[-1][1]
        d.check_context()
        with closing(solver_class(args)(engine, t, g.weights)) as solver:
            m.arm(d.bytes["owned"])
            try:
                time.sleep(.16)
                m.check()
                d.check_context()
                require(m.stats[-1][2] > 0, "no WDDM samples")
                row.update(status="running", train_jobs=len(solver.train))
                save()
                start = time.perf_counter()
                paused = 0
                for i in range(25, (args.probe or 1600) + 1, 25):
                    rec = solver.run(i)
                    stamp = time.perf_counter()
                    sec = stamp - start - paused
                    gap = rec["half_pct"]
                    require(math.isfinite(gap) and gap >= -1e-5, "invalid gap")
                    row["curve"].append(dict(it=i, solve=sec, training=rec["train_s"],
                        check=rec["eval_s"], half=gap, ev=[rec["bb_ev"], rec["sb_ev"]],
                        br=[rec["bb_br"], rec["sb_br"]]))
                    if gap <= .05 and not args.probe:
                        break
                    save()
                    paused += time.perf_counter() - stamp
                status = "probe" if args.probe else ("passed" if gap <= .05 else "limit")
                row.update(final=rec, elapsed=sec)
                d.check_context()
                if args.audit:
                    from replay import replay
                    row["status"] = "auditing"
                    save()
                    row["audit"] = replay(g, t, solver, args, row["curve"][-1])
                    require(row["audit"]["max_error_bb"] <= .0002, "CPU/GPU discrepancy")
                    require(status != "passed" or row["audit"]["half"] <= .05,
                            "FP64 did not confirm the quality target")
            finally:
                m.owned = 0
    row["memory"] = m.result()
    row["status"] = status
    if status == "passed":
        row.update(seconds=sec, ratio=sec / row["reference_s"])


def run(args):
    pack = read_pack(args.pack)
    features = [k for k in BASE + CANDIDATES if getattr(args, k)]
    algorithm = "alternating-dcfr-1.5-0-3"
    if args.g5_conv:
        from g5_conv import SCHEDULE
        algorithm = SCHEDULE
    elif args.g4_schedule:
        from g4_schedule import SCHEDULE
        algorithm = SCHEDULE
    elif args.g3_convergence:
        from g3_convergence import SCHEDULE
        algorithm = SCHEDULE
    elif args.g2_dcfr:
        from g2_dcfr import SCHEDULE
        algorithm = SCHEDULE
    args.output.mkdir(parents=True, exist_ok=False)
    build = build_info(features)
    failed = False
    for key in args.spots:
        file = args.output / (key + ".json")
        row = dict(format="riverline-art8/1", spot=key, features=features, build=build,
                   algorithm=algorithm, status="plan", curve=[],
                   started_utc=time.strftime("%FT%TZ", time.gmtime()))

        def save():
            tmp = file.with_suffix(".part")
            tmp.write_text(json.dumps(row, indent=2, allow_nan=False), encoding="utf8")
            tmp.replace(file)

        try:
            g, t, identity = configuration(key, pack)
            row.update(identity)
            layout(g, t, row, args)
            if not args.plan:
                solve(g, t, row, args, save)
        except Exception as exc:
            failed = True
            row.update(status="timeout" if isinstance(exc, TimeoutError) else "error",
                       error=str(exc))
            row.pop("seconds", None)
            row.pop("ratio", None)
            traceback.print_exc()
        save()
        print(key, row["status"], round(row.get("plan_mib", 0)), row.get("elapsed"),
              row.get("final", {}).get("half_pct"), flush=True)
        if (args.output / "STOP").exists():
            return 1
    return int(failed)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="new experiment directory")
    p.add_argument("--pack", type=Path, default=PACK)
    p.add_argument("--spots", nargs="+", choices=KEYS, default=KEYS)
    p.add_argument("--nvrtc", type=Path, default=ROOT / "target/profile-nvrtc/nvidia/cuda_nvrtc/bin")
    for flag in BASE + CANDIDATES + ("audit",):
        p.add_argument("--" + flag.replace("_", "-"), action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="host layout only, no GPU admission")
    mode.add_argument("--probe", type=int, help="fixed rounds, never counts as passed")
    args = p.parse_args(argv)
    if any(getattr(args, k) for k in G6):
        if not args.g5_reach or args.g5_conv or args.g5_river:
            p.error("G6 requires G5 reach with G4 river and discount")
        if args.g6_fp32 and (args.compact or args.g6_river or args.g6_mem or args.g6_align):
            p.error("--g6-fp32 replaces --compact for an isolated storage comparison")
    if any(getattr(args, k) for k in CANDIDATES) and not (
            args.river and args.iso and (args.compact or args.g6_fp32)):
        p.error("GPU experiments require --river --iso and an explicit storage format")
    if args.prune and not args.fusion:
        p.error("--prune requires --fusion")
    if any(getattr(args, k) for k in G3) and not all(getattr(args, k) for k in G2):
        p.error("G3 experiments require --graph --fusion --prune --g2-dcfr")
    if any(getattr(args, k) for k in G4):
        if not (args.g3_scan and args.g3_terminal) or args.g3_convergence:
            p.error("G4 requires --g3-scan --g3-terminal and the G2 regret discount")
    if any(getattr(args, k) for k in G5) and not all(getattr(args, k) for k in G4):
        p.error("G5 requires --g4-river --g4-update --g4-schedule")
    if len(set(args.spots)) != len(args.spots):
        p.error("duplicate case")
    if args.probe is not None and (not 25 <= args.probe <= 1600 or args.probe % 25):
        p.error("probe must be a multiple of 25 in 25..1600")
    args.nvrtc = args.nvrtc.resolve()
    return args


if __name__ == "__main__":
    raise SystemExit(run(parse()))
