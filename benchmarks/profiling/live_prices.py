"""Prospective explicit-jam experiment. Ten fresh solves, no resume or reuse."""

import argparse
from itertools import combinations
from math import isfinite
from pathlib import Path
import random
from time import perf_counter

import quick_prices
import amounts
from game import DCFR, Game
from menus import B, DECK, build_input, check, digest, read, write
from protocol import schedule
import runner
import seal


PRICES = amounts.AXES[0]
METRICS = ("bb_ev", "sb_ev", "bb_br", "sb_br", "half_pct")


def synthetic():
    board = ["Qs", "9s", "4h"]
    cards = [c for c in DECK if c not in board]
    hands = ["".join(pair) for pair in combinations(cards, 2)]
    random.Random(93).shuffle(hands)
    return dict(board=board, pot=2000, stack=9000, minBet=100,
                ranges=[dict.fromkeys(hands[:32], 1.0), dict.fromkeys(hands[-24:], 1.0)])


def config(price):
    return amounts.spec(amounts.replace(B, 0, [price]), B)


def choose(points):
    """Only OOP EVs from the four 32-round checkpoints enter the decision."""
    check(set(points) == set(PRICES), "missing or unexpected flop price")
    items = {}
    for price in PRICES:
        point = points[price]
        ev = quick_prices.number(point, "bb_ev")
        name = amounts.ticket(0, amounts.replace(B, 0, [price]))
        row = dict(rounds=point["rounds"], bb_ev=ev)
        if name == "anchor":
            # decide also ranks singleton IP groups. Supply the zero-sum projection
            # there so no IP observation is required. Discard those groups entirely.
            row["sb_ev"] = -ev
        items[name] = dict(curve=[row])
    groups = quick_prices.decide(items)["groups"]
    flop = next(g for g in groups if (g["seat"], g["street"]) == ("OOP", "flop"))
    check(len(flop["keep32"]) == 2, "incomplete shortlist")
    return dict(**flop, oop_ev_bb={str(p): points[p]["bb_ev"] for p in PRICES})


def metrics(row):
    return {k: quick_prices.number(row, k) for k in METRICS}


def job(out, phase, price, spot):
    folder = out / phase / str(price)
    stop = out / "STOP"
    check(not stop.exists(), "cancelled before job")
    cfg = config(price)
    checkpoints = [32] if phase == "screen" else [32, 64]
    plan = schedule(checkpoints[-1], checkpoints[:-1])
    expected = build_input(spot, cfg)
    game = Game(expected)
    bets = game.targets(0, 0, game.pot, 0, game.minimum, False)
    check(bets == [20 * price, 9000], "unexpected legal OOP flop targets")
    print(phase, price, checkpoints, flush=True)
    audit, _, status = runner.solve(folder, spot, cfg, plan, exploratory=True, cancel=stop)
    check(not stop.exists(), "cancelled after job")
    runner.validate(folder, spot, cfg, plan, exploratory=True)
    receipt = read(folder / "receipt.json")
    curve = receipt["schedule"]["curve"]
    check(read(folder / "input.json") == expected
          and digest(folder / "input.json") == status["inputSha256"] == receipt["inputSha256"]
          and receipt["handCounts"] == [32, 24] and receipt["algorithm"] == DCFR
          and [c["rounds"] for c in curve] == checkpoints and receipt["gpu"] == curve[-1]
          and status["iterations"] == checkpoints[-1]
          and status["stop"] == receipt["stopReason"] == "iteration-limit", "job drift")
    note = seal.record(folder)
    check(seal.strategy_id(note["banks"]) == note["strategySha256"], "bank identity")
    train = quick_prices.number(curve[-1], "train_s")
    check(0 < train <= status["end_to_end_s"], "invalid training duration")
    return dict(
        price=price, folder=folder.relative_to(out).as_posix(), targets_cbb=bets,
        input_sha256=receipt["inputSha256"], nodes=receipt["publicNodes"],
        table_bytes=receipt["fp32TableBytes"], build=receipt["buildSha256"],
        device=receipt["device"]["uuid"], strategy=note["strategySha256"],
        curve=[dict(rounds=c["rounds"], **metrics(c)) for c in curve],
        fp64=metrics(audit), train_s=train, end_to_end_s=status["end_to_end_s"],
    )


def compare(screen, promoted, control):
    for price, full in control.items():
        prefix = screen[price]
        for key in ("input_sha256", "nodes", "table_bytes", "targets_cbb"):
            check(prefix[key] == full[key], f"{price}: different {key}")
        check(prefix["curve"][0] == full["curve"][0], f"{price}: changed prefix")
        if price in promoted:
            cold = promoted[price]
            for key in ("input_sha256", "nodes", "table_bytes", "targets_cbb", "strategy", "curve"):
                check(cold[key] == full[key], f"{price}: changed {key}")
            for k in METRICS:
                check(abs(cold["fp64"][k] - full["fp64"][k]) <= 1e-12,
                      f"{price}: changed FP64 {k}")


def timing(rows, wall):
    train = sum(row["train_s"] for row in rows)
    check(isfinite(wall) and wall >= train, "invalid route timing")
    return dict(jobs=len(rows), wall_s=wall, train_s=train, overhead_s=wall-train,
                solve_s=sum(row["end_to_end_s"] for row in rows))


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    runner.env()
    spot = synthetic()
    write(out / "plan.json", dict(spot=spot, prices=PRICES, exploratory=True,
                                 order=["screen", "promoted", "control"],
                                 rule="OOP flop top 2 by 32-round GPU EV, ties lower price",
                                 configs={str(p): config(p) for p in PRICES}))
    start = perf_counter()
    screen = {p: job(out, "screen", p, spot) for p in PRICES}
    decision = choose({p: row["curve"][0] for p, row in screen.items()})
    frozen = out / "selection.json"
    write(frozen, decision)
    lock = digest(frozen)
    keep = decision["keep32"]
    promoted = {p: job(out, "promoted", p, spot) for p in keep}
    split = perf_counter()
    control = {p: job(out, "control", p, spot) for p in PRICES}
    end = perf_counter()
    check(not (out / "STOP").exists() and digest(frozen) == lock, "cancelled or selection changed")
    early = [*screen.values(), *promoted.values()]
    reference = list(control.values())
    rows = early + reference
    check(len({(r["device"], r["build"]) for r in rows}) == 1, "worker or device changed")
    compare(screen, promoted, control)
    ev = {p: row["curve"][-1]["bb_ev"] for p, row in control.items()}
    order = sorted(PRICES, key=lambda p: (-ev[p], p))
    best = min(keep, key=lambda p: (-ev[p], p))
    quick = timing(early, split-start)
    full = timing(reference, end-split)
    for row in rows:
        del row["device"]
    report = dict(
        exploratory=True, selection_sha256=lock, keep32=keep, order64=order, selected64=best,
        miss_top1=order[0] != keep[0], miss_top2=order[0] not in keep,
        loss_bb=ev[order[0]]-ev[best], matched_banks_per_promoted=50,
        quick=quick, full=full, quick_minus_full_s=quick["wall_s"]-full["wall_s"],
        total_wall_s=end-start, jobs=rows,
    )
    write(out / "summary.json", report)
    print("keep32", keep, "order64", order, "miss_top2", report["miss_top2"])
    print("quick", quick, "full", full, "quick minus full (s)", report["quick_minus_full_s"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="fresh experiment directory")
    run(parser.parse_args().out)
