"""Offline fixtures. This file is never imported by the worker."""

import argparse
import json
from hashlib import sha256
from itertools import combinations
from pathlib import Path

from game import DECK, STREETS, VERSION, check

SEED = "2065cb196d8e1ed1653627a22572c5f05297a1d2"
FRAME = "07646848abb5c8d470c6ee6f6956c456ecd3038e930aca0d229d5d0bf287f342"


def menus(rows):
    return {
        street: [{"bet": bet, "raise": r} for bet, r in seats]
        for street, seats in zip(STREETS, rows, strict=True)
    }


def baseline(path):
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == FRAME, "incorrect local frame")
    lines = raw.decode().splitlines()
    ranges = [
        {h: float(w) for h, w in (x.split(":") for x in line.split(","))}
        for line in lines[5:7]
    ]
    return dict(
        format=VERSION,
        board=lines[1].split(","),
        pot=2000,
        stack=9000,
        minBet=100,
        ranges=ranges,
        streetMenus=menus(
            [
                [("33%,75%", "60%")] * 2,
                [("50%,75%", "60%")] * 2,
                [("33%,75%", "60%"), ("75%,100%", "60%")],
            ]
        ),
    )


def public():
    def draw(key):
        return int(sha256((SEED + key).encode()).hexdigest(), 16)

    board = sorted(DECK, key=draw)[:3]
    hands = ["".join(p) for p in combinations([c for c in DECK if c not in board], 2)]
    ranges = []
    for seat, width in zip("AB", (420, 337)):
        order = sorted(hands, key=lambda h: draw(seat + h))
        ranges.append({h: (1 + draw(h + seat) % 10000) / 10000 for h in order[:width]})
    return dict(
        format=VERSION,
        board=board,
        pot=1351,
        stack=6700,
        minBet=50,
        ranges=ranges,
        streetMenus=menus(
            [
                [("30%,70%", "55%"), ("40%,85%", "65%")],
                [("45%,80%", "2.5x"), ("55%,90%", "70%")],
                [("25%,65%", "50%"), ("60%,110%", "75%")],
            ]
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--local-frame", type=Path)
    args = parser.parse_args()
    game = baseline(args.local_frame) if args.local_frame else public()
    with args.out.open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(game))
    print(game["board"])
