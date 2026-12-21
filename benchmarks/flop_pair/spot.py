"""Hash-pinned HU single-raised pot and integer-cbb IP action injection."""

from pathlib import Path
from math import fsum
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "sizing"))

from menus import PROFILE, SEATS, build_input, check, digest, parse_board, read  # noqa: E402
from game import Game, Tree, MIB, RUNTIME, STREETS, joint  # noqa: E402
from ranges import expand  # noqa: E402

REFERENCE = "e27c7dff45c60195c7bd6c5336c4bebac012f571bf81c7003e09773cae26fa0c"
BASE = "377620f2346d80ac23d9602029615b931db2d5dd"
DEV = "8h7d2c"
HOLDOUT = "Ks9s4h"
FIXED = (165, 375)
CAP = 6144 * MIB
POT = 500
BEHIND = 2750
RAISE = "3x"


def reference(path, board):
    """Read only SB open and BB flat, exactly as hu_srp_acceptance.mjs."""
    check(digest(path) == REFERENCE, "wrong local HU reference")
    ref = read(path)
    nodes = ref["nodes"]
    start = nodes["root"]
    (op,) = [a for a in start["actions"] if a["id"] == "raise-to-2.5"]
    reply = nodes[op["next"]]
    (flat,) = [a for a in reply["actions"] if a["id"] == "call"]
    check(
        start["player"] == "SB"
        and reply["player"] == "BB"
        and op["raiseToBb"] == 2.5
        and flat["outcome"] == "flop",
        "SB open / BB call required",
    )
    return physical(board, [flat["weights"], op["weights"]])


def physical(board, entries):
    cards = parse_board(board)
    ranges, summary = [], []
    for d, count in zip(entries, [820, 1106], strict=True):
        check(
            len(d) == count
            and all(type(w) is int and 0 < w <= 10000 for w in d.values()),
            "incomplete preflop map",
        )
        hands, info = expand({h: w / 10000 for h, w in d.items()}, cards)
        check(
            info["source"] == "physical" and info["positiveBefore"] == count,
            "physical hands required",
        )
        # Check the blocked set independently in the original card order.
        live = [w for h, w in d.items() if not set((h[:2], h[2:])).intersection(cards)]
        check(
            len(live) == len(hands)
            and abs(sum(live) / 10000 - fsum(hands.values())) < 1e-9,
            "unexpected reweighting",
        )
        ranges.append(hands)
        summary.append(info)
    if board == DEV:
        check(list(map(len, ranges)) == [730, 1004], "SRP acceptance fixture drift")
    return dict(board=cards, pot=POT, stack=BEHIND, minBet=100, ranges=ranges), summary


def pct(cbb):
    """1 cbb is exactly 0.2 percentage points of a 500 cbb pot."""
    check(type(cbb) is int and 100 <= cbb < BEHIND, "bad integer opening")
    n, r = divmod(cbb, 5)
    return (f"{n}.{2 * r}" if r else str(n)) + "%"


def profile(prices):
    check(
        2 <= len(prices) <= 8 and list(prices) == sorted(set(prices)),
        "ordered openings",
    )
    seats = (("50%", ",".join(map(pct, prices))), ("75%", "75%"), ("100%", "100%"))
    return dict(
        kind=PROFILE,
        streetMenus={
            st: [dict(bet=bet, **{"raise": RAISE}) for bet in pair]
            for st, pair in zip(STREETS, seats, strict=True)
        },
    )


def game(spot, prices):
    g = Game(build_input(spot, profile(prices)))
    check((g.pot, g.minimum) == (POT, 100), "unexpected SRP units")
    tree = Tree(g)
    root = tree.trunk[0]
    ip = tree.trunk[dict(root.edges)[0]]
    check(
        root.seat == 0
        and list(dict(root.edges)) == [0, 250]
        and ip.seat == 1
        and list(dict(ip.edges)) == [0, *prices],
        "actual opening amounts",
    )
    # IP has precisely one unopened flop decision. No substitution on a raise.
    check(
        [
            i
            for i, n in enumerate(tree.trunk)
            if n.kind == "d" and n.seat == 1 and n.edges[0][0] == 0
        ]
        == [dict(root.edges)[0]],
        "unexpected second IP flop opening",
    )
    return g, tree


def describe(spot, prices):
    g, t = game(spot, prices)
    ip = t.trunk[dict(t.trunk[0].edges)[0]]
    reply = {str(a): list(dict(t.trunk[j].edges)) for a, j in ip.edges if a}
    return dict(
        prices=list(prices),
        pct=[pct(a) for a in prices],
        replies=reply,
        seats=list(SEATS),
        hands=g.widths,
        joint=joint(g.masks, g.weights),
        nodes=t.nodes,
        cells=t.state // 8,
        turnCells=t.turn_cells,
        riverCells=t.river_cells,
        estimated=t.estimate,
        admissionBytes=t.estimate + RUNTIME,
    )
