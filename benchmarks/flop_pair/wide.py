"""P1-W diagnostic, opt-in. The P1 benchmark never selects this backend."""

import argparse
from contextlib import closing
from functools import partial
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter as now, sleep

import numpy as np

from evidence import collect, safe_json
from flow import checked
from measure import safe_home, settings
from menus import table, write
from protocol import schedule
from runner import solve, validate, worker
from seal import record, verify as verify_banks
from spot import (
    CAP,
    DEV,
    FIXED,
    HERE,
    HOLDOUT,
    check,
    digest,
    game,
    profile,
    read,
    reference,
)
from verify_pair import check_receipt
from wide_worker import IMAGE, WIDE, identity, pack

PROF = HERE.parent / "profiling"
SHORT = ("A1", "B1", "B2", "A2")
DEEP = ("B3", "A3")
EV_KEYS = ("sb_ev", "bb_ev", "sb_br", "bb_br")
SUPPLEMENT = "QsJhTd"


def build(ref):
    sys.path.append(str(PROF))
    from emit import compile_source, LIB
    from audit import Ranks

    image = compile_source(WIDE.read_text(encoding="ascii"), LIB).encode("ascii")
    IMAGE.parent.mkdir(exist_ok=True, parents=True)
    if not IMAGE.exists():
        with IMAGE.open("xb") as fp:
            fp.write(image)
    check(IMAGE.read_bytes() == image, "mismatched build, use a clean target")
    reports = []
    for board in (DEV, HOLDOUT, SUPPLEMENT):
        g, _ = game(reference(ref, board)[0], FIXED)
        original = Ranks(g)
        narrow = pack(g.widths, original)
        for (i, s, q), (j, u, z), h in zip(
            original.lookup, narrow.lookup, g.widths, strict=True
        ):
            coords = np.frombuffer(z, "<u4").reshape(1176, 3, h).transpose(0, 2, 1)
            unpacked = np.concatenate((coords & 65535, coords >> 16), axis=2)
            check(
                s == u
                and q == unpacked.tobytes()
                and i == np.frombuffer(j, "<u2").astype("<u4").tobytes(),
                "packing is not reversible",
            )
        reports.append(
            dict(
                board=board,
                widths=g.widths,
                original=sum(len(x) for s in original.lookup for x in s),
                packed=sum(len(x) for s in narrow.lookup for x in s),
            )
        )
    return dict(
        ptx=digest(IMAGE),
        source=digest(WIDE),
        host=reports,
        wrapper=digest(HERE / "wide_worker.py"),
        emit=digest(PROF / "emit.py"),
        differential=digest(PROF / "check_showdown.py"),
    )


def differential(spot, image):
    """Same device and same physical hand rows on A and B, outside timed solves."""
    sys.path.append(str(PROF))
    from audit import Ranks
    from driver import BudgetedDriver
    from monitor import Watch
    from training import Engine
    from check_showdown import compare
    from game import RUNTIME

    g, _ = game(spot, FIXED)
    ranks = Ranks(g)
    other = pack(g.widths, ranks)
    stop = now() + 120.0

    def poll():
        check(now() < stop, "differential timeout")

    class Both(Engine):
        def showdown_jobs(self, *args, **kwargs):
            original = self.lookup
            if kwargs.get("backend") == "showdown":
                self.lookup = self.packed
            try:
                return super().showdown_jobs(*args, **kwargs)
            finally:
                self.lookup = original

    with closing(Watch(poll)) as m, closing(BudgetedDriver()) as d:
        m.cap = CAP
        m.limit = min(m.limit, CAP - RUNTIME)
        e = Both(g, ranks, m, d, dcfr=True)
        e.packed = [[e.upload(col) for col in row] for row in other.lookup]
        # Keep both layouts during the independent differential only.
        e.static = d.bytes.copy()
        e.base = len(d.buffers)
        candidate = d.function(d.module_data(image), "showdown")
        sleep(0.3)
        m.check()
        m.baseline = m.stats[-1][1]
        rows = []
        for s in (0, 1):
            d.check_context()
            rows.append(compare(e, ranks, s, candidate))
            e.sample()
            e.free()
    return rows


def plan(label):
    ticks = settings()["validation"] if label in DEEP else [64]
    return schedule(ticks[-1], ticks[:-1])


def one(dest, spot, lib):
    tag = dest.name
    chosen = profile(FIXED)
    test = tag in SHORT
    args = plan(tag)
    check(
        not dest.exists() and shutil.disk_usage(dest.parent).free > 5 << 30, "scratch"
    )
    invoke = None
    if tag.startswith("B"):
        env = dict(os.environ, P1_WIDE_DIGEST=lib["ptx"])
        invoke = partial(worker, script=HERE / "wide_worker.py", process_env=env)
    start = now()
    _, _, status = solve(
        dest,
        spot,
        chosen,
        args,
        exploratory=test,
        workers=4,
        cap=CAP,
        timeout=560,
        cancel=dest.parent / "STOP",
        call_worker=invoke,
    )
    validate(dest, spot, chosen, args, exploratory=test)
    flow = {}
    seal = record(dest, read_metadata=checked(flow, True))
    check(flow["passed"], "flow")
    write(dest / "flow.json", flow)
    elapsed = now() - start
    check(elapsed <= 560.0 and status["ok"], "solve time limit")
    write(
        dest / "timed.json", dict(seconds=elapsed, tag=tag, id=seal["strategySha256"])
    )
    if test:
        # Only this fresh temporary diagnostic, after policy verification.
        file = dest / "policy.rlp"
        check(
            dest.name in SHORT and file.stat().st_size == seal["bytes"], "scratch size"
        )
        file.unlink()


def row(item, baseline, lib):
    r, st, tag = item["receipt"], item["status"], item["label"]
    a, run = item["audit"], item["timed"]
    deep = tag in DEEP
    verify_banks(item["banks"], st)
    base = baseline["receipt"]
    before = base["buildSha256"]
    candidate = tag.startswith("B")
    wanted = identity(before, lib["ptx"]) if candidate else before
    host = lib["host"][0]
    smaller = host["original"] - host["packed"]
    check(
        host["widths"] == base["handCounts"] and host["board"] == DEV and smaller > 0,
        "wrong packed game",
    )
    check(
        base["gpu"]["h2d"] - r["gpu"]["h2d"] == (smaller if candidate else 0)
        and (
            (base["gpu"]["owned"] - r["gpu"]["owned"] > smaller)
            if candidate
            else r["gpu"]["owned"] == base["gpu"]["owned"]
        ),
        "backend did not run",
    )
    check(
        st["schedule"] == plan(tag)
        and st["exploratory"] == (not deep)
        and item["flow"]["passed"]
        and item["flow"]["turn_banks"] == 49
        and r["algorithm"] == base["algorithm"]
        and r["buildSha256"] == wanted
        and r["inputSha256"] == base["inputSha256"]
        and r["publicNodes"] == base["publicNodes"]
        and r["fp32TableBytes"] == base["fp32TableBytes"]
        and r["device"]["name"] == base["device"]["name"]
        and tag == run["tag"]
        and run["id"] == item["banks"]["strategySha256"]
        and st["end_to_end_s"] <= run["seconds"] <= 560
        and (
            not deep
            or (
                run["id"] == baseline["banks"]["strategySha256"]
                and a["half_pct"] <= 0.5
                and all(abs(a[k] - baseline["audit"][k]) < 1e-10 for k in EV_KEYS)
            )
        ),
        "unmatched wide run",
    )
    reference_curve = base["schedule"]["curve"][: 8 if deep else 1]
    for src, dst in zip(reference_curve, r["schedule"]["curve"], strict=True):
        check(
            src["rounds"] == dst["rounds"] and all(src[k] == dst[k] for k in EV_KEYS),
            "score changed",
        )
    return dict(
        run=tag,
        rounds=r["gpu"]["rounds"],
        backend="wide" if tag.startswith("B") else "tile",
        nodes=r["publicNodes"],
        uploaded_bytes=r["gpu"]["h2d"],
        owned_bytes=r["gpu"]["owned"],
        train_s=r["gpu"]["train_s"],
        wall_s=run["seconds"],
        process_MiB=r["memory"]["local_peak"] / (1 << 20),
        device_MiB=r["memory"]["peak_used"] / (1 << 20),
        EV=a["sb_ev"],
        L=-a["bb_br"],
        U=a["sb_br"],
        half_pct=a["half_pct"],
        policy=run["id"],
    )


def report(rows):
    short = rows[:4]
    check(
        [r["run"] for r in short] == list(SHORT)
        and len({r["policy"] for r in short}) == 1,
        "short policies differ",
    )
    result = {}
    for part, block in (("short", short), ("deep", rows[4:])):
        if not block:
            continue
        times = {k: [x for x in block if x["run"][0] == k] for k in "AB"}
        change = {}
        for key in ("train_s", "wall_s", "process_MiB", "device_MiB"):
            a, b = (sum(r[key] for r in times[k]) / len(times[k]) for k in "AB")
            change[key] = dict(A=a, B=b, reduction_pct=100 * (1 - b / a))
        change["all_training_faster"] = all(
            b["train_s"] < a["train_s"]
            for a, b in zip(times["A"], times["B"], strict=True)
        )
        result[part] = change
    return result


def private(folder, tag):
    return {
        k: read(folder / name)
        for k, name in (
            ("receipt", "receipt.json"),
            ("status", "status.json"),
            ("audit", "audit.json"),
            ("banks", "bank-digests.json"),
            ("flow", "flow.json"),
        )
    } | (dict(label=tag, timed=read(folder / "timed.json")) if tag else {})


def run(home, ref, p1, deep):
    tic = now()
    if deep:
        check(read(home / "short.json")["all_training_faster"], "no short improvement")
    else:
        home.mkdir(parents=True, exist_ok=False)
    base = private(p1 / DEV / "fixed/final", None)
    spot = reference(ref, DEV)[0]
    lib = build(ref)
    if not deep:
        tests = differential(spot, IMAGE.read_bytes())
        write(home / "proof.json", dict(tests=tests, library=lib, seconds=now() - tic))
        print(
            "verified bytes",
            tests,
            "build and probe s",
            round(now() - tic, 2),
            flush=True,
        )
    else:
        check(read(home / "proof.json")["library"] == lib, "code changed")
    rows = []
    for k in SHORT + (DEEP if deep else ()):
        dest = home / k
        if (k in DEEP) == deep:
            one(dest, spot, lib)
        item = private(dest, k)
        rec = row(item, base, lib)
        check(
            item["receipt"]["device"]["uuid"] == base["receipt"]["device"]["uuid"],
            "changed device",
        )
        rows.append(rec)
        print(
            k,
            *(round(rec[key], 4) for key in ("train_s", "wall_s", "process_MiB")),
            rec["policy"],
            flush=True,
        )
        if len(rows) > 1 and k not in DEEP:
            check(rows[0]["policy"] == rec["policy"], "strategy changed")
    key = "deep" if deep else "short"
    note = report(rows)[key]
    write(home / (key + ".json"), note)
    print(key, note)


def export(home, out):
    out.mkdir(exist_ok=False, parents=True)
    devices = set()
    deep = (home / "deep.json").is_file()
    proof = read(home / "proof.json")
    safe_json(proof)
    write(out / "proof.json", proof)
    items = []
    for tag in SHORT + (DEEP if deep else ()):
        q = collect(home / tag, out, tag, devices)
        q["timed"] = read(home / tag / "timed.json")
        safe_json(q)
        items.append(q)
    check(len(devices) == 1, "GPU mismatch")
    write(out / "jobs.json", items)
    write(out / "index.json", {p.name: digest(p) for p in sorted(out.iterdir())})


def derive(root, out, baseline):
    check(
        read(root / "index.json")
        == {
            p.name: digest(p) for p in sorted(root.iterdir()) if p.name != "index.json"
        },
        "diagnostic corruption",
    )
    proof = read(root / "proof.json")
    lib = proof["library"]
    check(
        lib["source"] == digest(WIDE)
        and lib["wrapper"] == digest(HERE / "wide_worker.py")
        and lib["emit"] == digest(PROF / "emit.py")
        and lib["differential"] == digest(PROF / "check_showdown.py"),
        "experiment changed",
    )
    for seat, test in enumerate(proof["tests"]):
        h, v = baseline["receipt"]["handCounts"][:: (1 if seat == 0 else -1)]
        check(
            test["seat"] == seat
            and (h, v) == (test["hero"], test["opponent"])
            and test["rows"] == 1176
            and test["matched_floats"] == 1176 * h
            and test["cpu_values"] > 0
            and len(bytes.fromhex(test["sha256"])) == 32,
            "showdown differential",
        )
    items = read(root / "jobs.json")
    safe_json(items)
    check(
        len(proof["tests"]) == 2
        and tuple(x["label"] for x in items) in (SHORT, SHORT + DEEP),
        "incomplete sequence",
    )
    rows = []
    for j in items:
        check_receipt(root, j)
        rows.append(row(j, baseline, lib))
    summary = report(rows)
    check(
        "deep" not in summary or summary["short"]["all_training_faster"],
        "deep not admitted",
    )
    out.mkdir(exist_ok=False, parents=True)
    table(out / "paired.csv", rows)
    write(out / "comparison.json", summary)
    print(
        len(items),
        "timed runs. Checkpoints, archive hashes, residency and replays agree.",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="task", required=True)
    p = sub.add_parser("build")
    p.add_argument("source", type=Path)
    for action in ("short", "deep"):
        p = sub.add_parser(action)
        p.add_argument("home", type=safe_home)
        p.add_argument("source", type=Path)
        p.add_argument("p1", type=safe_home)
    p = sub.add_parser("export")
    p.add_argument("home", type=safe_home)
    p.add_argument("out", type=Path)
    p.add_argument("--main", type=Path, default=HERE / "results/evidence")
    a = ap.parse_args()
    if a.task == "build":
        print(build(a.source))
    elif a.task == "export":
        from verify_pair import verify

        original = verify(a.main, [DEV])[DEV][1]["fixed/final"]
        export(a.home, a.out / "evidence")
        derive(a.out / "evidence", a.out / "tables", original)
    else:
        run(a.home, a.source, a.p1, a.task == "deep")
