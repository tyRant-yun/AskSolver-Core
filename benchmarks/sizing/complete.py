"""Lift a compact policy into the two unilateral games without action translation.

On shared histories use the actual M x M strategy. After the first unmatched
opponent amount use the constrained seat's M x W (or W x M) continuation.
The untouched opponent's best response is computed over all of W. The reverse
transfer measures the two robust seats' joint performance on the compact tree.
"""

from contextlib import ExitStack

import numpy as np

from menus import check, read
from evaluate import evaluate, resident
from audit import bank_sizes
from reader import metadata


def game_equal(g, other):
    return (
        g.board == other.board
        and g.masks == other.masks
        and g.weights == other.weights
        and g.pot == other.pot
        and g.stack == other.stack
        and g.minimum == other.minimum
    )


def shared(compact, wide, seat):
    """Match by the full sequence of card ordinals and cbb targets, never action index."""
    links = [[], []]
    m, w = compact.trunk + compact.group, wide.trunk + wide.group

    def visit(i, j):
        x, y = m[i], w[j]
        check(
            (x.kind, x.seat, x.amount, x.card) == (y.kind, y.seat, y.amount, y.card),
            "history mismatch",
        )
        child = dict(y.edges)
        check(all(a in child for a, _ in x.edges), "non-nested menu")
        if x.kind == "d" and x.seat == seat:
            check([a for a, _ in x.edges] == list(child), "constrained player changed")
            if i < compact.ntrunk:
                links[0].append(
                    (x.offset, y.offset, len(x.edges) * compact.widths[seat])
                )
            else:
                links[1].append((compact.keys[i], wide.keys[j], len(x.edges)))
        for a, u in x.edges:
            visit(u, child[a])

    visit(0, 0)
    check(len(links[1]) == compact.slots[seat], "missing shared infosets")
    return links


class Overlay:
    def __init__(self, stack, sources, inward):
        self.stack = stack
        self.sources = sources
        self.inward = inward

    def bind(self, game, tree):
        self.readers = []
        for s, folder in self.sources.items():
            file = self.stack.enter_context((folder / "policy.rlp").open("rb"))
            og, ot, summary = metadata(
                file, read(folder / "receipt.json")["manifestSha256"]
            )
            resident(summary)
            check(game_equal(game, og), "spot mismatch")
            file.seek(0)
            small, large = (tree, ot) if self.inward else (ot, tree)
            links = shared(small, large, s)
            self.readers.append((s, file, bank_sizes(ot), small, large, links))

    def __call__(self, k, raw):
        for s, fp, sizes, small, large, links in self.readers:
            source = np.fromfile(fp, "<f4", count=sizes[k])
            check(len(source) == sizes[k], "short policy")
            if k:
                m = small.infos[k - 1][2][s]
                w = large.infos[k - 1][2][s]
            for x, y, n in links[int(k > 0)]:
                if k:
                    a, p = m[2 * x], m[2 * x + 1]
                    b, q = w[2 * y], w[2 * y + 1]
                    check(p == q, "incompatible pitches")
                    n *= p & 65535
                else:
                    a, b = x, y
                dst, src = (a, b) if self.inward else (b, a)
                raw[dst : dst + n] = source[src : src + n]


def stitch(compact, oop, ip, workers=4):
    def run(target, sources, inward):
        with ExitStack() as stack:
            return evaluate(
                target / "policy.rlp",
                read(target / "receipt.json")["manifestSha256"],
                workers=workers,
                overlay=Overlay(stack, sources, inward),
            )[0]

    left = run(oop, {0: compact}, False)
    right = run(ip, {1: compact}, False)
    paired = run(compact, {0: oop, 1: ip}, True)
    curr = read(compact / "audit.json")
    wide = [read(x / "audit.json") for x in (oop, ip)]
    check(
        left["sb_br"] >= curr["sb_br"] - 1e-7
        and right["bb_br"] >= curr["bb_br"] - 1e-7,
        "response lost a compact option",
    )
    check(
        wide[0]["sb_br"] >= paired["sb_br"] - 1e-7
        and wide[1]["bb_br"] >= paired["bb_br"] - 1e-7,
        "paired response inconsistent",
    )
    return dict(
        sharedOOP=left,
        sharedIP=right,
        robustCompact=paired,
        stitchedHalfBB=(left["sb_br"] + right["bb_br"]) / 2,
        robustHalfBB=(wide[0]["sb_br"] + wide[1]["bb_br"]) / 2,
    )
