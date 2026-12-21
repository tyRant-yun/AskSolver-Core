"""P1-T frozen-price transfer vs fresh search. Independent of P1's paid arms."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import subprocess
import sys
from time import perf_counter as now

from measure import (
    CAP,
    DEV,
    HERE,
    HOLDOUT,
    PIN,
    TRIALS,
    read,
    write,
    check,
    digest,
    profile,
    reference,
    safe_home,
    settings,
    solve_one,
)
from spot import FIXED, describe, game
from menus import build_input
from run import pool
from runner import worker, Rejected
from union import evaluate_common
from query import verified

TRANSFER_PIN = "c8a7937e7578db26e840a62cca09ff80100658c32ef2bace44418f9f01b7bbac"
TRANSFER = (127, 363)
THIRD = "QsJhTd"
ROUTES = ("fixed", "transfer", "adaptive")


def verify_spec():
    p = HERE / "transfer-v1.json"
    d = read(p)
    check(
        digest(p) == TRANSFER_PIN
        and d["parent"] == PIN
        and d["discovery"] == DEV
        and tuple(d["frozen"]) == TRANSFER
        and tuple(d["routes"]) == ROUTES
        and d["evaluation"] == [HOLDOUT, THIRD],
        "transfer protocol changed",
    )
    return settings()


def sealed(home):
    """No P1-T evidence until both primary experiments and all their audits close."""
    for b in (DEV, HOLDOUT):
        folder = home / b
        seen, finals = pool(folder)
        for a, c in sorted(set(seen) - set(finals)):
            d = folder / "audit" / f"{a}-{c}"
            check(
                read(d / "done.json")["sha"] == digest(d / "result.json"),
                "P1 incomplete",
            )
    check(
        tuple(read(home / DEV / "adaptive/arm.json")["selected"]) == TRANSFER,
        "transfer wasn't the dev winner",
    )


def reuse(home, board, arm):
    if board != HOLDOUT:
        return None
    d = home / board
    complete = read(d / "complete.json")
    if arm != "transfer":
        return d / arm / "final", complete["arms_s"][arm]
    seen, finals = pool(d)
    if TRANSFER in finals:
        p = finals[TRANSFER]
        return p, read(p.parent / "arm.json")["validation_s"]
    if TRANSFER in seen:
        p = d / "audit" / f"{TRANSFER[0]}-{TRANSFER[1]}"
        return p, read(p / "done.json")["seconds"]
    return None


def launch(home, d, source, board, arm, cfg):
    old = reuse(home, board, arm)
    if old is not None:
        folder, cost = old
        return folder, dict(
            origin="P1", job=folder.relative_to(home).as_posix(), seconds=cost
        )
    args = [sys.executable, "-B", str(HERE / "recommend.py")]
    if arm == "adaptive":
        args += ["discover", str(d / arm)]
    else:
        spec = d / f"{arm}.profile.json"
        write(spec, profile(FIXED if arm == "fixed" else TRANSFER))
        args += ["solve", str(d / arm), "--profile", str(spec)]
    start = now()
    subprocess.run([*args, "--reference", str(source), "--board", board], check=True)
    elapsed = now() - start
    answer = read(d / arm / "answer.json")
    seconds = read(d / arm / "final/result.json")["wall_s"]
    search = arm == "adaptive"
    check(
        (seconds if search else elapsed) <= cfg["validationSeconds"]
        and (not search or elapsed - seconds <= cfg["screenSeconds"])
        and answer["elapsed_s"] <= elapsed,
        "transfer clock",
    )
    return d / arm / "final", dict(
        origin="P1-T", job=f"{board}/{arm}/final", seconds=elapsed
    )


def compare(paths, source, d, board, clock, archive):
    start = now()
    cfg = verify_spec()
    spot, _ = reference(source, board)
    with ExitStack() as opened:
        streams, games, trees, jobs = zip(
            *(opened.enter_context(verified(p, archive)) for p in paths), strict=True
        )
        pairs = [j["pair"] for j in jobs]
        check(
            pairs[:2] == [list(FIXED), list(TRANSFER)]
            and len({j["build"] for j in jobs}) == 1,
            "not a transfer comparison",
        )
        check(
            all(
                g.spec == build_input(spot, profile(p))
                for g, p in zip(games, pairs, strict=True)
            ),
            "spot mismatch",
        )
        prices = sorted(set(sum(pairs, [])))
        shape = describe(spot, prices)
        write(d / "joint-input.json", build_input(spot, profile(prices)))
        try:
            pre = worker(
                ["preflight", d / "joint-input.json", "--cap", CAP],
                d / "preflight.json",
            )
        except Rejected:
            pre = read(d / "preflight.json")
            check(pre.get("code") == "gpu-out-of-memory", "unexpected preflight")
        check(
            pre["inputSha256"] == digest(d / "joint-input.json")
            and pre["estimatedGpuBufferBytes"] == shape["estimated"]
            and pre["publicNodes"] == shape["nodes"],
            "preflight shape",
        )
        g, t = game(spot, prices)
        t.layouts(g.masks, g.cards)
        results = evaluate_common(g, t, streams, trees, pairs, cfg["workers"])
        check(
            abs(jobs[0]["ev"]["sb_ev"] - results[0]["sb_ev"]) < 1e-8, "fixed projection"
        )
        for job, v in zip(jobs, results, strict=True):
            check(abs(job["lower"] - v["lower"]) < 1e-8, "changed BB BR")
    elapsed = now() - start
    charges = {k: x["seconds"] + elapsed for k, x in clock.items()}
    check(
        elapsed <= cfg["commonSeconds"]
        and max(charges.values()) <= cfg["budgetSeconds"],
        "common cap",
    )
    return dict(
        shape=shape,
        results=results,
        common_s=elapsed,
        charges_s=charges,
        manifests=[x["manifest"] for x in jobs],
    )


def run(home, target, source, archive):
    cfg = verify_spec()
    sealed(home)
    target.mkdir(parents=True, exist_ok=False)
    for b in (HOLDOUT, THIRD):
        tick = now()
        d = target / b
        d.mkdir()
        clock = {}
        paths = []
        for k in ROUTES:
            print("P1-T", b, k, flush=True)
            p, clock[k] = launch(home, d, source, b, k, cfg)
            paths.append(p)
        result = compare(paths, source, d, b, clock, archive)
        result.update(
            board=b, settings=TRANSFER_PIN, clock=clock, incremental_s=now() - tick
        )
        write(d / "result.json", result)
        print(
            b, result["charges_s"], "incremental", result["incremental_s"], flush=True
        )


def audit(target, source):
    cfg = verify_spec()
    d = target / THIRD
    for b in (HOLDOUT, THIRD):
        check(
            read(target / b / "result.json")["settings"] == TRANSFER_PIN,
            "finish both transfer cases",
        )
    spot, _ = reference(source, THIRD)
    already = {tuple(read(d / k / "final/result.json")["pair"]) for k in ROUTES}
    trials = [
        read(d / "adaptive" / f"probe-{i + 1:02}" / "result.json")
        for i in range(TRIALS)
    ]
    todo = {tuple(p["pair"]): p for p in trials if tuple(p["pair"]) not in already}
    root = d / "audit"
    root.mkdir(exist_ok=True)
    for ab, probe in sorted(todo.items()):
        p = root / f"{ab[0]}-{ab[1]}"
        if (p / "done.json").exists():
            check(
                read(p / "done.json")["sha"] == digest(p / "result.json"),
                "changed transfer audit",
            )
            continue
        tick = now()
        r = solve_one(
            p,
            spot,
            ab,
            cfg,
            "holdback",
            target / "STOP",
            tick + cfg["validationSeconds"],
        )
        check(
            r["input"] == probe["input"] and abs(probe["score"] - r["score"]) < 1e-7,
            "transfer prefix",
        )
        write(
            p / "done.json", dict(sha=digest(p / "result.json"), seconds=now() - tick)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["run", "audit"])
    parser.add_argument("primary", type=safe_home)
    parser.add_argument("target", type=safe_home)
    parser.add_argument("source", type=Path)
    parser.add_argument("--archive", type=Path)
    a = parser.parse_args()
    if a.mode == "run":
        run(a.primary, a.target, a.source, a.archive)
    else:
        audit(a.target, a.source)
