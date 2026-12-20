"""Exploratory 32-round single-street prices and offline 64-round backtest."""

import argparse
from math import isfinite
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sizing"))
from amounts import AXES, replace, ticket  # noqa: E402
from menus import B, SEATS, check, read, write  # noqa: E402


def load():
    return read(HERE / "results/evidence/paused.json")


def plan():
    for seat, label in enumerate(SEATS):
        for i, street in enumerate(("flop", "turn", "river")):
            jobs = {p: ticket(seat, replace(B, i, [p])) for p in AXES[i]}
            yield label, street, jobs


EXPECTED = {name for _, _, jobs in plan() for name in jobs.values()}


def number(point, key):
    x = point.get(key)
    check(type(x) in (int, float) and isfinite(x), f"invalid {key}")
    return x


def ranking(points, jobs, seat, rounds):
    ev = {}
    for price, name in jobs.items():
        if name in points:
            point = points[name]
            check(isinstance(point, dict) and type(point.get("rounds")) is int
                  and point["rounds"] == rounds, f"{name}: expected round {rounds}")
            ev[price] = number(point, "bb_ev" if seat == "OOP" else "sb_ev")
    return sorted(ev, key=lambda p: (-ev[p], p))


def decide(items):
    """Each job may be a bare prefix. No completion, timing or later EV required."""
    check(set(items) <= EXPECTED, "unknown job or duplicate anchor alias")
    points = {k: v["curve"][0] for k, v in items.items() if v.get("curve")}
    groups = []
    promote = set()
    for seat, street, jobs in plan():
        order = ranking(points, jobs, seat, 32)
        promote.update(jobs[p] for p in order[:2])
        groups.append(dict(seat=seat, street=street, order32=order, keep32=order[:2],
                           missing32=sorted(set(jobs) - set(order))))
    return dict(groups=groups, promote=sorted(promote), missing=sorted(EXPECTED - points.keys()))


def training(items, promote):
    """Cumulative training seconds. Charge the shared baseline once per phase."""
    prefix = full = restart = tail = 0.0
    for name in sorted(items):
        a, b = items[name]["curve"]
        t, end = number(a, "train_s"), number(b, "train_s")
        check(0 <= t <= end, f"{name}: invalid cumulative training")
        prefix += t
        full += end
        if name in promote:
            restart += end
            tail += end - t
    return dict(jobs=len(items), kept=len(set(items).intersection(promote)),
                prefix32_s=prefix, full64_s=full, cold_s=prefix + restart,
                resume_s=prefix + tail)


def backtest(items):
    result = decide(items)
    complete, recorded = {}, {}
    for name, item in items.items():
        curve = item.get("curve", [])
        check(len(curve) <= 2, f"{name}: unexpected checkpoint")
        if len(curve) == 2:
            check(type(curve[1].get("rounds")) is int and curve[1]["rounds"] == 64,
                  f"{name}: expected round 64")
            recorded[name] = item
        if item.get("complete") is True:
            check(name in recorded, f"{name}: missing completed checkpoint")
            complete[name] = item
    points = {k: v["curve"][1] for k, v in complete.items()}
    for group, (seat, _, jobs) in zip(result["groups"], plan(), strict=True):
        order = ranking(points, jobs, seat, 64)
        keep = group["keep32"]
        # Do not refill an unconfirmed selection with a hindsight replacement.
        group.update(order64=order, incomplete=sorted(set(group["order32"]) - set(order)),
                     full_axis=len(order) == len(jobs),
                     miss_top1=order[0] != keep[0] if len(order) >= 2 else None,
                     miss_top2=order[0] not in keep if len(order) >= 3 else None)
    result.update(
        exploratory=True, board="8h7d2c", explicit_jam=True,
        incomplete=sorted(set(items) - set(complete) - set(result["missing"])),
        completed_training=training(complete, result["promote"]),
        recorded_training=training(recorded, result["promote"]),
    )
    return result


def summary(report):
    yield "8h7d2c | exploratory, explicit jam | prices in % pot, ties favor lower price"
    for g in report["groups"]:
        yield (f"{g['seat']} {g['street']}: keep32 {g['keep32']}, order64 {g['order64']}, "
               f"missing {g['missing32']}, incomplete {g['incomplete']}")
    yield "Promote (unique): " + ", ".join(report["promote"])
    for k in (1, 2):
        misses = [g[f"miss_top{k}"] for g in report["groups"] if g[f"miss_top{k}"] is not None]
        yield f"Top {k} missed observed 64 winner: {sum(misses)}/{len(misses)} testable axes"
    for label in ("completed_training", "recorded_training"):
        t = report[label]
        yield (f"{label}: {t['jobs']} jobs, {t['kept']} promoted, full {t['full64_s']:.3f}s, "
               f"cold {t['cold_s']:.3f}s, resume {t['resume_s']:.3f}s")
    yield "Recorded includes unfinished curves with both times. Estimates exclude setup and I/O."


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    dest = parser.parse_args().out
    data = backtest(load())
    dest.mkdir(parents=True, exist_ok=False)
    write(dest / "prices.json", data)
    text = "\n".join(summary(data))
    (dest / "prices.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
