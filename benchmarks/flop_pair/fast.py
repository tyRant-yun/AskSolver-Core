"""P1-S. A single cold change to P1-T on QsJhTd: halve only the scout horizon."""

import argparse
from pathlib import Path
import subprocess
import sys
from time import perf_counter as now

from transfer import THIRD, ROUTES, compare
from measure import (
    HERE,
    PIN,
    CAP,
    FIXED,
    TRIALS,
    settings,
    safe_home,
    remaining,
    solve,
    validate,
    schedule,
    solve_one,
    record,
    checked,
    profile,
    reference,
    describe,
    propose,
    choose,
    check,
    read,
    digest,
    write,
)
from recommend import open_prices

SHORT_PIN = "922489560a3fc3e65e393cde5aff81ca38f442ee677e5ee374bd30e381afd52b"


def protocol():
    cfg = settings()
    path = HERE / "fast-v1.json"
    d = read(path)
    check(
        digest(path) == SHORT_PIN
        and d["parent"] == PIN
        and d["board"] == THIRD
        and d["order"] == [*ROUTES, "short"]
        and [2 * x for x in d["screen"]] == cfg["screen"],
        "fast protocol",
    )
    return cfg, d


def score_short(curve):
    check([p["rounds"] for p in curve] == [32, 48, 64], "wrong fast checkpoints")
    return 0.5 * (curve[1]["sb_ev"] + curve[2]["sb_ev"])


def scout(d, spot, pair, cfg, fast, stop, end):
    begin = now()
    shape = describe(spot, pair)
    ticks = fast["screen"]
    plan = schedule(ticks[-1], ticks[:-1])
    menu = profile(pair)
    _, _, state = solve(
        d,
        spot,
        menu,
        plan,
        cap=CAP,
        timeout=remaining(stop, end),
        cancel=stop,
        workers=cfg["workers"],
        exploratory=True,
    )
    validate(d, spot, menu, plan, exploratory=True)
    note = {}
    seal = record(d, read_metadata=checked(note, False))
    write(d / "flow.json", note)
    r = read(d / "receipt.json")
    check(
        note["passed"]
        and r["publicNodes"] == shape["nodes"]
        and r["algorithm"] == cfg["algorithm"]
        and r["stopReason"] == "iteration-limit"
        and r["handCounts"] == shape["hands"]
        and r["limitBytes"] == CAP
        and r["estimatedGpuBufferBytes"] == shape["estimated"],
        "short job",
    )
    score = score_short(r["schedule"]["curve"])
    # Same treatment as P1. Only this fresh job's verified transient scout.
    p = d / "policy.rlp"
    check(
        d.name.startswith("probe-")
        and p.stat().st_size == seal["bytes"] == state["archiveBytes"],
        "bad scratch",
    )
    p.unlink()
    item = dict(
        pair=list(pair),
        score=score,
        shape=shape,
        build=r["buildSha256"],
        input=r["inputSha256"],
        prefix=r["gpu"]["sb_ev"],
        wall_s=now() - begin,
    )
    write(d / "scout.json", item)
    remaining(stop, end)
    print(d.name, pair, "score", score, "s", item["wall_s"], flush=True)
    return item


def short_run(out, source, start):
    # No access to the long route or its selected pair until this process exits.
    cfg, fast = protocol()
    spot, _ = reference(source, THIRD)
    open_prices(spot, profile(FIXED))
    out.mkdir(exist_ok=False, parents=True)
    history = []
    for i in range(1, TRIALS + 1):
        pair, why = propose("adaptive", history)
        write(out / f"proposal-{i:02}.json", dict(pair=pair, how=why))
        history.append(
            scout(
                out / f"probe-{i:02}",
                spot,
                pair,
                cfg,
                fast,
                out / "STOP",
                start + fast["screenSeconds"],
            )
        )
    pair = choose(history)
    write(out / "menu.profile.json", profile(pair))
    frozen = now()
    check(frozen - start <= fast["screenSeconds"], "scout overtime")
    r = solve_one(
        out / "final",
        spot,
        pair,
        cfg,
        "validation",
        out / "STOP",
        frozen + cfg["validationSeconds"],
    )
    i = next(x for x in history if x["pair"] == list(pair))
    prefix = read(out / "final/receipt.json")["schedule"]["curve"][0]
    check(
        i["input"] == r["input"]
        and prefix["rounds"] == 64
        and abs(prefix["sb_ev"] - i["prefix"]) < 1e-7,
        "different rerun",
    )
    write(
        out / "selection.json",
        dict(
            pair=pair,
            screen_s=frozen - start,
            validation_s=now() - frozen,
            settings=SHORT_PIN,
        ),
    )


def run(t_home, out, source):
    start = now()
    subprocess.run(
        [
            sys.executable,
            "-B",
            __file__,
            "arm",
            str(out),
            str(source),
            "--start",
            repr(start),
        ],
        check=True,
    )
    elapsed = now() - start
    d = t_home / THIRD
    prior = read(d / "result.json")
    clock = dict(prior["clock"], short=dict(seconds=elapsed))
    paths = [d / k / "final" for k in ROUTES] + [out / "final"]
    res = compare(paths, source, out, THIRD, clock, None)
    check(res["manifests"][:-1] == prior["manifests"], "different long arm")
    res.update(
        clock=clock, incremental_s=now() - start, selection=read(out / "selection.json")
    )
    write(out / "summary.json", res)
    print("same judge", res["charges_s"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["arm", "run"])
    p.add_argument("out", type=safe_home)
    p.add_argument("source", type=Path)
    p.add_argument("--transfer", type=safe_home)
    p.add_argument("--start", type=float)
    a = p.parse_args()
    if a.mode == "arm":
        short_run(a.out, a.source, a.start)
    else:
        check(
            a.transfer is not None and (a.transfer / THIRD / "result.json").exists(),
            "P1-T first",
        )
        run(a.transfer, a.out, a.source)
