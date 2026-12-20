"""Read both constrained seats as a single compact policy, preserving joint reach.

Only serve aligned, single-infoset reads by the standard archive reader.
The two policy files stay unchanged. A wider opponent never supplies the
reach probabilities on the other side of a shared decision.
"""

from bisect import bisect_right
from contextlib import contextmanager
from functools import lru_cache
from itertools import accumulate

from menus import check
from audit import bank_sizes
from complete import game_equal, shared
from game import Game, Tree
from inspect_policy import opened


def offsets(tree):
    return list(accumulate(bank_sizes(tree), initial=0))


class PairedView:
    def __init__(self, tree, sides):
        self.tree, self.starts = tree, offsets(tree)
        self.sides = [
            (fp, t, offsets(t), shared(tree, t, seat))
            for seat, (fp, _, t) in enumerate(sides)
        ]
        self.bank = lru_cache(3)(self._map)
        self.pos = None

    def _map(self, group):
        reads = {}
        for s, (fp, t, starts, common) in enumerate(self.sides):
            if group:
                small = self.tree.infos[group - 1][2][s]
                big = t.infos[group - 1][2][s]
            for x, y, size in common[int(group > 0)]:
                if group:
                    p = small[2 * x + 1]
                    check(p == big[2 * y + 1], "different hand layouts")
                    x, y, size = small[2 * x], big[2 * y], size * (p & 65535)
                if size:
                    check(x not in reads, "overlapping histories")
                    reads[x] = (fp, 4 * (starts[group] + y), 4 * size)
        check(
            sum(v[2] for v in reads.values())
            == 4 * (self.starts[group + 1] - self.starts[group]),
            "unmapped policy cells",
        )
        return reads

    def seek(self, offset):
        check(
            0 <= offset <= 4 * self.starts[-1] and not offset % 4,
            "invalid strategy offset",
        )
        self.pos = offset // 4
        return offset

    def read(self, size):
        if size == 0:
            return b""
        check(self.pos is not None, "expected seek")
        group = bisect_right(self.starts, self.pos) - 1
        check(group < len(self.starts) - 1, "past end")
        fp, offset, width = self.bank(group)[self.pos - self.starts[group]]
        check(size == width, "request must cover a single information set")
        fp.seek(offset)
        buf = fp.read(size)
        check(len(buf) == size, "short source")
        self.pos = None
        return buf


@contextmanager
def paired(oop, ip):
    """Validate all 100 source banks before the first read."""
    with opened(oop) as left, opened(ip) as right:
        game, other = left[1], right[1]
        check(game_equal(game, other), "different inputs")
        menus = {
            k: [v[0], other.spec["streetMenus"][k][1]]
            for k, v in game.spec["streetMenus"].items()
        }
        g = Game({**game.spec, "streetMenus": menus})
        tree = Tree(g)
        tree.layouts(g.masks, g.cards)
        view = PairedView(tree, [left, right])
        try:
            yield view, g, tree
        finally:
            view.bank.cache_clear()
