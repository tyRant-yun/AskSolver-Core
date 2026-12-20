"""CPU-only differential tests of the ART8 turn quotient and policy expansion."""
from functools import lru_cache
from math import nextafter
from pathlib import Path
import sys
import unittest

import numpy as np

import iso
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "cuda/worker"), str(ROOT / "tests/oracle")]
import game
from exact import DECK, strength


def tiny(board="2s 7s Js"):
    spec = dict(
        format=game.VERSION, board=board.split(), pot=200, stack=500, minBet=100,
        ranges=[{"AcKc": .6, "AdKd": .6, "AhKh": .6, "QsTs": .3},
                {"AcQc": .7, "AdQd": .7, "AhQh": .7, "KsTs": .4, "AsQs": .2}],
        streetMenus={st: [{"bet": "" if st == "flop" else "jam", "raise": ""},
                          {"bet": "", "raise": ""}] for st in game.STREETS},
    )
    return game.Game(spec)


def evaluator(g, t):
    """Read the physical bank by traversal order, without layout tables.

    Evaluate both EV and BR in FP64. Sum opponent reach before maximizing
    each hand, including folds, blocked deals, ties and the ART8 rake.
    """
    masks = [np.array(side, dtype=np.int64) for side in g.masks]
    match = (masks[0][:, None] & masks[1][None, :]) == 0

    @lru_cache(None)
    def score(hand, low, high):
        return strength(tuple(DECK[c] for c in [*g.board, low, high])
                        + (hand[:2], hand[2:]))

    def values(turn, raw):
        boards = [1 << turn] + [(1 << turn) | (1 << r) for r in g.cards if r != turn]
        rivers = [r for r in g.cards if r != turn]
        chance = {}
        for r, river in enumerate(rivers):
            ranks = [[None if h & boards[r + 1] else score(hand, *sorted((turn, river)))
                      for h, hand in zip(ms, names, strict=True)]
                     for ms, names in zip(g.masks, g.hands, strict=True)]
            chance[r] = np.array([[0 if a is None or b is None else (a > b) - (a < b)
                                   for b in ranks[1]] for a in ranks[0]], dtype=float)
        offset, policy = 0, {}
        for river in (True, False):
            for i, n in enumerate(t.group, t.ntrunk):
                if n.kind != "d" or (n.card >= 0) != river:
                    continue
                live = (masks[n.seat] & boards[n.card + 1]) == 0
                a = len(n.edges)
                end = offset + a * live.sum()
                block = raw[offset:end].reshape(a, -1).astype(float)
                policy[i] = np.zeros((a, len(live)))
                policy[i][:, live] = block / block.sum(axis=0)
                offset = end
        if offset != len(raw):
            raise ValueError("unexpected policy length")

        def visit(i, hero, reach):
            n = t.group[i - t.ntrunk]
            if n.kind == "d":
                if n.seat == hero:
                    sub = np.array([visit(child, hero, reach) for _, child in n.edges])
                    return np.array([(sub[:, 0] * policy[i]).sum(axis=0), sub[:, 1].max(axis=0)])
                return sum(visit(j, hero, reach * prob)
                           for (_, j), prob in zip(n.edges, policy[i], strict=True))
            if n.kind == "c":
                return sum(visit(j, hero, reach) for _, j in n.edges) / 44
            legal = match & ((masks[0][:, None] | masks[1][None, :]) & boards[n.card + 1] == 0)
            fee = min(300., .1 * n.amount)
            if n.kind == "f":
                matrix = legal * (-n.amount if n.seat == hero else n.amount - fee)
            else:
                sign = chance[n.card] * (1 - 2 * hero)
                matrix = legal * (sign * (n.amount - fee / 2) - fee / 2)
            x = (matrix.T if hero else matrix) @ reach
            return np.array([x, x])

        return [visit(t.ntrunk, s, np.asarray(g.weights[1 - s])) / 45 for s in range(2)]
    return values


class IsoTest(unittest.TestCase):
    def test_veto(self):
        for s in (0, 1):
            g = tiny("2s 7s Jh")
            self.assertEqual(len(iso.Orbits(g).cards), 36)
            # A single original weight differs even though FP32 cannot tell.
            i = next(i for i, hand in enumerate(g.hands[s]) if 'Ac' in hand)
            g.weights[s][i] = nextafter(g.weights[s][i], 1)
            t = game.Tree(g)
            old = (t.state, t.estimate)
            self.assertEqual(iso.plan(g, t)["iso_turn_groups"], 49)
            self.assertEqual((t.state, t.estimate), old)
            self.assertIs(t.infos, t.iso.full_infos)
            self.assertRaises(ValueError, iso.plan, g, t)
        self.assertEqual(len(iso.Orbits(tiny("2s 7c Jh")).cards), 49)

    def test_physical_replay(self):
        g = tiny()
        t = game.Tree(g)
        self.assertEqual(iso.plan(g, t)["iso_turn_groups"], 23)
        o = t.iso
        self.assertEqual(len(o.perms), 6)
        self.assertEqual(len(t.frontier), 1)
        self.assertEqual(t.state, 8 * (t.units[0] + sum(x[0] for x in t.infos)))
        self.assertEqual(sorted(i for group in o.members for i in group), list(range(49)))
        rng = np.random.default_rng(129)
        replay = evaluator(g, t)
        worst = 0.
        for k, turn in enumerate(o.cards):
            raw = rng.uniform(.01, 1., t.infos[k][0]).astype("f4")
            representative = replay(turn, raw)
            for i in o.members[k]:
                expanded = iso.expand(g, t, i, raw)
                physical = replay(g.cards[i], expanded)
                for s in range(2):
                    mapped = representative[s][:, o.inverse[i][s]]
                    worst = max(worst, np.max(np.abs(mapped - physical[s])))
                    blocked = (np.asarray(g.masks[s]) & (1 << g.cards[i])) != 0
                    self.assertTrue((mapped[:, blocked] == 0).all())
                    self.assertTrue((physical[s][1] + 1e-12 >= physical[s][0]).all())
        print(f"49 physical turns x 48 rivers, both seats EV and BR, max error {worst:.3g} cbb")
        self.assertLess(worst, 1e-12)


if __name__ == "__main__":
    unittest.main()
