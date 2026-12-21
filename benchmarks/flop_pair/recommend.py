"""One local SRP. Discover, inspect or re-solve an editable pair under P1 rules.

Only run.py implements the matched benchmark and common-game evaluation.
This entry point never reads benchmark outcomes.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter as now

from measure import safe_home, settings, solve_one
from menus import build_input, write
from game import Game
from search import GAP, HIGH, LOW, TRIALS, choose, propose
from spot import BEHIND, FIXED, POT, check, describe, digest, profile, read, reference


def open_prices(spot, menu):
    """Ask the engine for the actual edges. Never silently round a user's pair."""
    g = Game(build_input(spot, menu))
    check(
        (g.pot, g.stack, g.minimum) == (POT, BEHIND, 100),
        "P1 expects a 5 bb pot, 27.5 bb behind and 1 bb minimum",
    )
    edges = g.targets(0, 1, POT, 0, g.minimum, 0)
    check(
        len(edges) == 2 and LOW <= edges[0] <= edges[1] - GAP and edges[1] <= HIGH,
        "expected two legal starts between 20% and 150%, separated by at least 12 points",
    )
    check(
        menu == profile(edges),
        "change only flop[1].bet using canonical percentages on the 0.2 point grid",
    )
    return tuple(edges)


def perform(home, spot, mode, menu, source_sha):
    stamp = now()
    cfg = settings()
    pair = open_prices(spot, menu)
    home.mkdir(parents=True, exist_ok=False)
    write(
        home / "request.json", dict(mode=mode, source=source_sha, board=spot["board"])
    )
    stop = home / "STOP"
    if mode == "discover":
        history = []
        for step in range(1, TRIALS + 1):
            pair, why = propose("adaptive", history)
            write(home / f"proposal-{step:02}.json", dict(pair=pair, how=why))
            history.append(
                solve_one(
                    home / f"probe-{step:02}",
                    spot,
                    pair,
                    cfg,
                    "screen",
                    stop,
                    stamp + cfg["screenSeconds"],
                )
            )
        pair = choose(history)
        menu = profile(pair)
    check(open_prices(spot, menu) == pair, "profile roundtrip")
    shape = describe(spot, pair)
    write(home / "menu.profile.json", menu)
    write(home / "shape.json", shape)
    if mode == "plan":
        # Local-only. Includes the physical hands and weights.
        write(home / "input.json", build_input(spot, menu))
        print(json.dumps(shape, indent=2))
        return
    begin = now()
    r = solve_one(
        home / "final",
        spot,
        pair,
        cfg,
        "validation",
        stop,
        begin + cfg["validationSeconds"],
    )
    result = dict(
        pair=list(pair),
        pct=shape["pct"],
        replies=shape["replies"],
        own_ev=r["ev"]["sb_ev"],
        interval=[r["lower"], r["upper"]],
        half_pct=r["ev"]["half_pct"],
        manifest=r["manifest"],
        before_solve_s=begin - stamp,
        elapsed_s=now() - stamp,
    )
    write(home / "answer.json", result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "solve", "discover"])
    parser.add_argument("home", type=safe_home)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--reference", type=Path, help="pinned HU reference, requires --board"
    )
    src.add_argument("--spot", type=Path, help="physical postflop spot without a menu")
    parser.add_argument("--board", help="three cards, e.g. 8h7d2c")
    parser.add_argument("--profile", type=Path, help="edit flop[1].bet in a P1 profile")
    a = parser.parse_args()
    if bool(a.reference) != bool(a.board):
        parser.error("--board must be supplied exactly with --reference")
    if a.profile and a.mode == "discover":
        parser.error("discovery chooses a new pair, omit --profile")
    if a.mode == "solve" and not a.profile:
        parser.error("use --profile for a chosen pair")
    spot = reference(a.reference, a.board)[0] if a.reference else read(a.spot)
    menu = read(a.profile) if a.profile else profile(FIXED)
    perform(a.home, spot, a.mode, menu, digest(a.reference or a.spot))


if __name__ == "__main__":
    main()
