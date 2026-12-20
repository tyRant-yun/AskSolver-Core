"""Public HU menu contract and a hash-pinned, local-only PR15 input adapter."""

import csv
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORKER = ROOT / "cuda" / "worker"
sys.path.insert(0, str(WORKER))

from game import DECK, STREETS, VERSION, Game, check, exact, loads  # noqa: E402

SOURCE = Path.home() / "Riverline-GPU-Astra-20261212"
DEV = "8h7d2c"
MONO = "2c7c8c"
HOLDOUT = ("As7d2c", "Ks9s4h", "QsJhTd", "KhKs6d", "6s5s4s", "Th6d3c")
SEATS = ("OOP", "IP")
PROFILE = "hu-general-postflop/8"
# A seat menu is an immutable tuple of (opening percentages, raise percentages).
W0 = (((33, 75, 150), (60, 150)), ((75, 150), (60, 150)), ((75, 150), (60, 150)))
W = (((33, 75, 150), (60, 150)), ((75, 200), (60, 100)), ((75, 150), (60, 100)))
B = (((75,), (60,)),) * 3
D = (((33, 75), (60,)), *B[1:])
PINS = loads((HERE.parent / "compact_menu/source.json").read_text())


def subsets(values):
    return [t for k in range(1, len(values) + 1) for t in combinations(values, k)]


OPTIONS = tuple(tuple(product(subsets(b), subsets(r))) for b, r in W)
ALL = tuple(product(*OPTIONS))  # 21 x 9 x 9 per seat. Last entry is the full W.
INDEX = {m: i for i, m in enumerate(ALL)}


def eligible(m):
    return all(len(b) <= 2 and len(r) == 1 for b, r in m)


def key(m):
    return "|".join("/".join(map(str, b)) + "+" + "/".join(map(str, r)) for b, r in m)


BY_KEY = {key(m): m for m in ALL}


def cells(m):
    return sum(len(b) + len(r) for b, r in m)


def subset(a, b):
    return all(
        set(x) <= set(y)
        for pair, wide in zip(a, b, strict=True)
        for x, y in zip(pair, wide, strict=True)
    )


def pct(values):
    return ",".join(f"{v}%" for v in values)


def profile(oop, ip):
    return dict(
        kind=PROFILE,
        streetMenus={
            street: [{"bet": pct(m[k][0]), "raise": pct(m[k][1])} for m in (oop, ip)]
            for k, street in enumerate(STREETS)
        },
    )


def read(path):
    return loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, data):
    with Path(path).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def table(path, rows):
    rows = list(rows)
    check(bool(rows), "no rows")
    with Path(path).open("x", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def digest(path):
    with Path(path).open("rb") as f:
        h = sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
        return h.hexdigest()


def build_input(spot, chosen):
    exact(spot, ("board", "pot", "stack", "minBet", "ranges"))
    exact(chosen, ("kind", "streetMenus"))
    check(chosen["kind"] == PROFILE, "expected editable product profile")
    spec = dict(format=VERSION, **spot, streetMenus=chosen["streetMenus"])
    Game(spec)
    return spec


def parse_board(s):
    check(len(s) == 6, "expected three cards, e.g. 8h7d2c")
    cards = [s[i : i + 2] for i in (0, 2, 4)]
    check(len(set(cards)) == 3 and set(cards) <= set(DECK), "invalid flop")
    return cards


def hand_class(a, b):
    return "".join(sorted([a[0], b[0]])) + ("s" if a[1] == b[1] else "o")


def support(weights, board):
    pairs = combinations([c for c in DECK if c not in board], 2)
    return {
        a + b: weights[hand_class(a, b)] for a, b in pairs if weights[hand_class(a, b)]
    }


def frame(root, rel, flop):
    path = root / rel
    check(digest(path) == PINS[rel], f"incorrect PR15 source: {rel}")
    lines = path.read_text().splitlines()
    board = parse_board(flop)
    check(
        lines[:5]
        == ["riverline-flop-capacity/1", ",".join(board), "2000", "9000", "100"],
        "frame identity mismatch",
    )
    classes = []
    for line in lines[5:7]:
        physical = {}
        for entry in line.split(","):
            hand, w = entry.split(":")
            a, b = sorted([hand[:2], hand[2:]], key=DECK.index)
            check(a != b and a + b not in physical and 0 < float(w) <= 1, "bad combo")
            physical[a + b] = float(w)
        weights = {}
        for a, b in combinations([c for c in DECK if c not in board], 2):
            label, weight = hand_class(a, b), physical.get(a + b, 0.0)
            check(weights.setdefault(label, weight) == weight, "suit-sensitive input")
        check(
            len(weights) == 169 and support(weights, board) == physical,
            "frame roundtrip",
        )
        classes.append(weights)
    return classes


def real_spot(board, lab=SOURCE):
    """Never infer missing hands from user data. Only these two verified fixtures."""
    classes = frame(lab, "fo10-stream-04/open10.frame", DEV)
    check(
        classes == frame(lab, "open10-mono/open10.frame", MONO), "preflop ranges differ"
    )
    cards = parse_board(board)
    return dict(
        board=cards,
        pot=2000,
        stack=9000,
        minBet=100,
        ranges=[support(seat, cards) for seat in classes],
    )


def public_spot():
    """Portable integration fixture. Unrelated to the private, weighted benchmark."""
    from fixtures import public

    spec = public()
    # Match the SPR used by the demonstration to keep the full W tree affordable.
    return dict(
        board=spec["board"], ranges=spec["ranges"], pot=2000, stack=9000, minBet=100
    )


def local_labels(g, scan):
    """Bits describe *legal amounts*, including mandatory SPR jams and merged targets."""
    from functools import lru_cache
    from copy import copy

    if scan:
        check(
            g.spec["streetMenus"] == profile(W, W)["streetMenus"],
            "scan needs both W seats",
        )
    template = copy(g)
    template.menus = [[None, None] for _ in STREETS]

    @lru_cache(None)
    def labels(st, s, p, high, last, raised):
        targets = g.targets(st, s, p, high, last, raised)
        masks = {a: 0 for a in targets}
        if scan:
            for i, option in enumerate(OPTIONS[st]):
                template.menus[st][s] = [
                    [("pot", 100 * n) for n in sizes] for sizes in option
                ]
                for move in template.targets(st, s, p, high, last, raised):
                    masks[move] |= 1 << i
            check(
                all(x & (1 << (len(OPTIONS[st]) - 1)) for x in masks.values()),
                "non-nested actions",
            )
        else:
            masks = {a: 1 for a in targets}
        mandatory = (1 << (len(OPTIONS[st]) if scan else 1)) - 1
        return {**dict.fromkeys((-2, -1, 0), mandatory), **masks}

    return labels
