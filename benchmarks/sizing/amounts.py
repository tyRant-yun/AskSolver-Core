"""Literal wager search with a fresh game solve for every price trial.

Units of the menu are integer percentage points of the live pot. The explicit
jam is legal at every decision with chips left and is never counted as a slot.
"""

from menus import B, DEV, SEATS, check, key, profile, read, real_spot, write
from protocol import schedule
from runner import env, solve, validate

PROBE = schedule(64, [32])
SHORTLIST = schedule(160, [64, 112])
# Wide, intentionally unequal spacing. Interpolation runs after the anchor tests.
AXES = ((29, 47, 75, 108), (48, 75, 112, 168), (50, 75, 127, 181))
LIMITS = ((17, 145), (32, 215), (32, 235))


def spec(oop, ip):
    config = profile(oop, ip)
    for street in config["streetMenus"].values():
        for side in street:
            side["bet"] += ",jam"
            side["raise"] += ",jam"
    return config


def replace(m, st, numbers):
    sizes = tuple(sorted(set(numbers)))
    check(
        sizes and all(type(x) is int and 0 < x <= 400 for x in sizes), "invalid wager"
    )
    return m[:st] + ((sizes, m[st][1]),) + m[st + 1 :]


def order(hero, opponent, seat):
    return (hero, opponent) if seat == 0 else (opponent, hero)


def job(home, name, spot, pair, plan, workers=4):
    path = home / name
    cfg = spec(*pair)
    # One public stop marker for the whole route. The worker polls it during training.
    stop = home.parent / "STOP"
    check(not stop.exists(), "cancelled before job")
    if path.exists():
        status = validate(path, spot, cfg, plan, exploratory=plan in (PROBE, SHORTLIST))
        audit = read(path / "audit.json")
    else:
        print("BEGIN", name, *map(key, pair), flush=True)
        audit, _, status = solve(
            path,
            spot,
            cfg,
            plan,
            workers=workers,
            cancel=stop,
            exploratory=plan in (PROBE, SHORTLIST),
        )
        print(
            "DONE",
            name,
            status["iterations"],
            round(audit["bb_ev"], 7),
            round(audit["half_pct"], 6),
            round(status["end_to_end_s"], 2),
            flush=True,
        )
    return status, audit


def ticket(s, m):
    return (
        "anchor"
        if m == B
        else SEATS[s] + "-" + "_".join("-".join(map(str, b)) for b, _ in m)
    )


def seed_menus():
    yield B
    for st, axis in enumerate(AXES):
        for x in axis:
            if x != 75:
                yield replace(B, st, [x])


def probe(home, spot, s, m, workers=4, deeper=False):
    name = ticket(s, m)
    stage = "shortlist" if deeper else "search"
    status, a = job(
        home / stage,
        name,
        spot,
        order(m, B, s),
        SHORTLIST if deeper else PROBE,
        workers,
    )
    return dict(
        job=name,
        seat=SEATS[s],
        menu=key(m),
        ev=a[("bb_ev", "sb_ev")[s]],
        halfPct=a["half_pct"],
        lower=-a[("sb_br", "bb_br")[s]],
        upper=a[("bb_br", "sb_br")[s]],
        manifest=status["manifestSha256"],
        seconds=status["end_to_end_s"],
    )


def seeds(home, spot, workers=4):
    rows = []
    for s in range(2):
        for m in seed_menus():
            rows.append(probe(home, spot, s, m, workers))
    dest = home / "seed.json"
    if dest.exists():
        check(read(dest) == rows, "changed seed trials")
    else:
        write(dest, rows)
    return rows


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--board", default=DEV)
    parser.add_argument("--workers", type=int, default=4)
    a = parser.parse_args()
    data = real_spot(a.board)
    folder = a.root / a.board
    folder.mkdir(exist_ok=True, parents=True)
    seeds(folder, data, a.workers)
