"""Turn two preflop HU range files into a blocker-correct spot, without renormalizing.

Each source is a raw class (AKs, AKo, AA) map, raw physical (KcAh) map,
or Range Studio's current-range export. Missing keys have zero weight.
Never infer a hand class's missing suits from a physical map.
"""

from decimal import Decimal, InvalidOperation
from itertools import combinations
from math import fsum, isfinite

from menus import DECK, SEATS, W, build_input, check, digest, parse_board, profile, read


def cbb(raw):
    try:
        bb = Decimal(str(raw))
    except InvalidOperation:
        raise ValueError("enter an amount in big blinds") from None
    check(
        bb.is_finite() and 0 < bb <= 10000 and bb == bb.quantize(Decimal(".01")),
        "amount must be positive and exact to 0.01 bb",
    )
    return int(100 * bb)


def label(a, b):
    # Deck index order is low rank to high rank. Always list the high rank first.
    return b[0] + a[0] + ("" if a[0] == b[0] else "s" if a[1] == b[1] else "o")


PAIRS = tuple(combinations(DECK, 2))
CLASSES = {label(a, b) for a, b in PAIRS}


def expand(data, board):
    check(type(data) is dict and data, "expected nonempty preflop weights")
    studio = "format" in data
    if studio:
        check(
            data["format"] == "preflop-range-demo-v1"
            and data.get("unit") == "probability_0_to_1"
            and type(data.get("weights")) is dict
            and set(data["weights"]) == CLASSES,
            "expected Range Studio current range, not anchors or a river frame",
        )
        weights = data["weights"]
    else:
        weights = data
    check(
        all(
            type(w) in (int, float) and 0 <= w <= 1 and isfinite(w)
            for w in weights.values()
        ),
        "weights must be probabilities in [0,1]",
    )
    physical = {}
    if set(weights) <= CLASSES:
        mode = "studio" if studio else "classes"
        physical = {a + b: weights.get(label(a, b), 0) for a, b in PAIRS}
    else:
        mode = "physical"
        for h, w in weights.items():
            check(
                type(h) is str and len(h) == 4 and h[:2] in DECK and h[2:] in DECK,
                "use only high-rank-first classes or only four-character physical combos",
            )
            a, b = sorted([h[:2], h[2:]], key=DECK.index)
            check(a != b and a + b not in physical, "duplicate or self-colliding hand")
            physical[a + b] = w
    total = fsum(physical.values())
    if studio:
        count = data.get("combos")
        check(
            type(count) in (float, int) and abs(count - total) < 1e-7,
            "Range Studio combo count changed",
        )
    before = {h: w for h, w in physical.items() if w > 0}
    live = {
        h: w for h, w in before.items() if h[:2] not in board and h[2:] not in board
    }
    check(live, "empty after board removal")
    info = dict(
        source=mode,
        positiveBefore=len(before),
        positiveAfter=len(live),
        blocked=len(before) - len(live),
        weightBefore=total,
        weightAfter=fsum(live.values()),
    )
    if studio:
        info["declaredSynthetic"] = data.get("synthetic") is True
    return live, info


def sources(args):
    if not args.ranges:
        check(
            all(
                x is None
                for x in (args.flop, args.pot_bb, args.stack_bb, args.min_bet_bb)
            ),
            "--flop and the bb amounts require --ranges",
        )
        return None, None
    check(
        all(x is not None for x in (args.flop, args.pot_bb, args.stack_bb)),
        "--ranges requires --flop, --pot-bb, --stack-bb",
    )
    board = parse_board(args.flop)
    result = dict(
        board=board,
        pot=cbb(args.pot_bb),
        stack=cbb(args.stack_bb),
        minBet=cbb(args.min_bet_bb if args.min_bet_bb is not None else "1"),
        ranges=[],
    )
    info = []
    for seat, path in zip(SEATS, args.ranges, strict=True):
        w, entry = expand(read(path), board)
        result["ranges"].append(w)
        info.append(dict(seat=seat, sha256=digest(path), **entry))
    build_input(result, profile(W, W))
    return result, info
