"""Exact shape census over the price lattice. No CFR solves and no combined tree."""

import argparse
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from spot import CAP, DEV, FIXED, HOLDOUT, POT, check, profile
from game import MIB, RUNTIME, Game, Tree, sizes
from menus import build_input, parse_board, table, write
from search import LOW, HIGH, domain, design


def capacity(board, widths, depth):
    stub = dict(
        board=parse_board(board),
        pot=POT,
        stack=100 * depth - 250,
        minBet=100,
        ranges=[{"KdAc": 1}, {"AhJs": 1}],
    )
    g = Game(build_input(stub, profile(FIXED)))
    # Tree's shape calculation needs the two physical widths only.
    g.widths = list(widths)
    big, small = max(widths), min(widths)

    @lru_cache(None)
    def count(a, b):
        text = profile(sorted((a, b)))["streetMenus"]["flop"][1]["bet"]
        g.menus[0][1] = (sizes(text, False), g.menus[0][1][1])
        t = Tree(g)
        # Two FP32 work arenas depend on a single rounded pad.
        return np.array(
            [t.estimate - 8 * big * t.pad, t.ntrunk, t.nodes, t.state // 8],
            dtype=np.int64,
        )

    # Affine node/cell counts over disjoint subtrees hanging off one IP node.
    # Use only legal two-price plans for the anchors. Keep twice the contribution
    # of a price so the common fixed overhead can be split without rounding.
    mid = (LOW + HIGH) // 2
    a, b, c = count(LOW, mid), count(LOW, HIGH), count(mid, HIGH)
    low, high = a + b - c, b + c - a
    values = np.stack(
        [
            2 * count(k, HIGH) - high if k < mid else 2 * count(LOW, k) - low
            for k in range(LOW, HIGH + 1)
        ]
    )
    pairs = domain()[0]
    u, v = (pairs - LOW).T
    raw = values[u] + values[v]
    check(not np.any(raw % 2), "non-integral reconstruction")
    raw //= 2
    n = raw[:, 1]
    total = raw[:, 0] + 8 * big * ((3 * big * n + small - 1) // small) + RUNTIME
    for aa, bb in [
        *design(),
        (LOW, LOW + 60),
        (HIGH - 60, HIGH),
        *combinations([111, 175, 275, 417, 522, 689], 2),
    ]:
        expected = count(aa, bb)
        check(
            np.array_equal(expected * 2, values[aa - LOW] + values[bb - LOW]),
            "non-separable shape, redo explicit plans",
        )
    i, j = int(np.argmin(total)), int(np.argmax(total))
    return dict(
        board=board,
        depth=depth,
        hands=list(widths),
        pairs=len(pairs),
        within_cap=int(np.sum(total <= CAP)),
        min_bytes=int(total[i]),
        min_pair=pairs[i].tolist(),
        max_bytes=int(total[j]),
        max_pair=pairs[j].tolist(),
        min_nodes=int(raw[:, 2].min()),
        max_nodes=int(raw[:, 2].max()),
        max_cells=int(raw[:, 3].max()),
        distinct_limits=len(set(total)),
        anchor_checks=25,
    )


def snapshot(board, widths):
    # Compare the planned design at deeper starting stacks without changing
    # any active job or attributing a solve to a capacity-only plan.
    for depth in (30, 40, 100):
        for pair in design():
            stub = dict(
                board=parse_board(board),
                pot=POT,
                stack=100 * depth - 250,
                minBet=100,
                ranges=[{"KdAc": 1}, {"AhJs": 1}],
            )
            g = Game(build_input(stub, profile(pair)))
            g.widths = list(widths)
            t = Tree(g)
            yield dict(
                board=board,
                depth=depth,
                small=pair[0],
                large=pair[1],
                nodes=t.nodes,
                estimate_MiB=(t.estimate + RUNTIME) / MIB,
                under_cap=t.estimate + RUNTIME <= CAP,
            )


def derive(evidence, out):
    from menus import read

    out.mkdir(exist_ok=False, parents=True)
    census, locked = [], []
    for b in (DEV, HOLDOUT):
        widths = read(evidence / b / "control.json")["preflight"]["handCounts"]
        census.append(capacity(b, widths, 30))
        locked.extend(snapshot(b, widths))
    write(out / "domain.json", census)
    table(out / "depth.csv", locked)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    derive(a.evidence, a.out)
