"""Hand-calculated report checks. Run with python -B -S -m unittest study.test_reports."""
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .reports import aggregate, chance, compare, hand, node, range_report
from .store import Study, write


BOARD = ["2c", "7d", "Jh", "9s", "4c"]
DECK = [r + s for r in "23456789TJQKA" for s in "cdhs"]
META = dict(gameId="river", contextId="spot", currency="bb")


def river(call_first):
    """Facing 1 into 2 bb. KK beats QQ, loses to AA. Pad page 1 with dead rows."""
    deck = [c for c in DECK if c not in BOARD and c[0] not in "AKQ"]
    padding = [a + b for a, b in combinations(deck, 2)][:100]
    hands = [(h, 0, False, False) for h in padding]
    hands += [("AcAd", 1, True, call_first), ("AsAh", 3, True, True),
              ("QcQd", 4, False, False), ("4cAc", 0, False, False)]
    # The 1 bb bet is refunded on fold. At call, all reaching hands beat KK.
    calls = 3 + int(call_first)
    for path, mass, pot, ev, eq in (
        ([], 8, 3, [3*calls/8, 3*(8-calls)/8], [.5, .5]),
        ([0], 8-calls, 2, [0, 2], [None, None]),
        ([1], calls, 4, [4, 0], [1, 0]),
    ):
        rows = []
        for combo, weight, wins, call in hands:
            reach = weight if not path or path[0] == call else 0
            rows.append(dict(
                combo=combo, reach=reach, opponentMass=int(combo != "4cAc"), jointMass=reach,
                ev=(ev[0] if path else 3 * int(call)) if reach else None,
                eq=int(wins) if reach and path != [0] else None,
                strategy=None if path or combo == "4cAc" else [1-int(call), int(call)],
                actionEv=[0, 3 if wins else -1] if reach and not path else None))
        villain = dict(combo="KcKd", reach=1, opponentMass=mass, jointMass=mass,
                       eq=eq[1], ev=ev[1], strategy=None, actionEv=None)
        yield dict(path=path, board=BOARD, kind="terminal" if path else "decision",
                   actor=None if path else 0, actions=[] if path else ["fold", "call"],
                   potBb=pot, absoluteReach=mass/8, ev=ev, eq=eq, rows=[rows, [villain]],
                   frequencies=None if path else [1-calls/8, calls/8])


class Summaries:
    """Only the summary reads used by cross-board and chance queries."""
    def __init__(self, *nodes, **meta):
        self.meta = dict(META, **meta)
        self.nodes = {tuple(n["path"]): n for n in nodes}

    def summary(self, path):
        return self.nodes[tuple(path)]

    def children(self, path):
        return [n for p, n in self.nodes.items() if p and p[:-1] == tuple(path)]


def decision(card="4c", **changes):
    return dict(dict(path=[card], board=BOARD[:4] + [card], actor=0, kind="decision",
                     actions=["fold", "call"], potBb=3, absoluteReach=.25,
                     ev=[1.5, 1.5], eq=[.5, .5], frequencies=[.5, .5]), **changes)


class ReportTests(unittest.TestCase):
    def archive(self, call_first=False, reports=None):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "river.rls"
        db = Study(path, write(path, META, river(call_first) if reports is None else reports))
        self.addCleanup(db.close)
        return db

    def test_paged_range_and_unchosen_actions(self):
        db = self.archive()
        first = hand(db, [], 0, "AdAc")
        self.assertEqual(first["combo"], "AcAd")
        self.assertEqual(first["actionLossBb"], [3, 0])
        self.assertEqual(first["strategyLossBb"], 3)
        self.assertEqual(first["eqr"], 0)
        queen = hand(db, [], 0, "QcQd")
        self.assertIsNone(queen["eqr"])
        self.assertEqual(queen["actionLossBb"], [0, 1])
        self.assertIsNone(hand(db, [], 1, "KcKd")["actionLossBb"])
        self.assertIsNone(hand(db, [1], 0, "AsAh")["strategyLossBb"])
        self.assertEqual(node(db, [0])["eqr"], [None, None])
        view = range_report(db, (), 0)
        self.assertEqual(len(view["rows"]), 104)
        self.assertTrue(view["rows"][-1]["blocked"])
        self.assertEqual(view["rows"][0]["strategy"], [1, 0])
        self.assertIsNone(view["rows"][0]["ev"])
        self.assertIsNone(view["classes"]["A4s"]["ev"])
        self.assertIsNone(view["classes"]["A4s"]["frequencies"])
        aces = view["classes"]["AA"]
        self.assertEqual(aces["frequencies"], [.25, .75])
        self.assertEqual((aces["share"], aces["ev"], aces["eqr"]), (.5, 2.25, .75))
        with self.assertRaises(KeyError):
            hand(db, [], 0, "AdKs")
        with self.assertRaises(ValueError):
            chance(db, [])
        json.dumps([first, view], allow_nan=False)

    def test_shared_card_changes_class_weights(self):
        # Three compatible deals. AcAd blocks the flush. AsAh can lose to it.
        def row(combo, opponents, eq):
            return dict(combo=combo, reach=1, opponentMass=opponents, jointMass=opponents,
                        eq=eq, ev=2*eq, strategy=None, actionEv=None)

        report = dict(path=[], board=["2c", "7c", "Jh", "9s", "4c"], kind="terminal",
                      actor=None, actions=[], potBb=2, absoluteReach=1, frequencies=None,
                      ev=[4/3, 2/3], eq=[2/3, 1/3],
                      rows=[[row("AcAd", 1, 1), row("AsAh", 2, .5)],
                            [row("AcJc", 1, 1), row("QcQd", 2, 0)]])
        aces = range_report(self.archive(reports=[report]), [], 0)["classes"]["AA"]
        self.assertAlmostEqual(aces["eq"], 2/3)
        self.assertAlmostEqual(aces["ev"], 4/3)
        self.assertEqual(aces["eqr"], 1)

    def test_same_game_deltas(self):
        a, b = self.archive(), self.archive(True)
        diff = compare(a, b, [])
        self.assertEqual(diff["delta"]["frequencyPp"], [-12.5, 12.5])
        self.assertEqual(diff["delta"]["ev"], [.375, -.375])
        folded = compare(a, b, [0])["delta"]
        self.assertEqual(folded["absoluteReach"], -.125)
        self.assertEqual(folded["eq"], [None, None])
        self.assertIsNone(folded["frequencies"])
        json.dumps(diff, allow_nan=False)

    def test_chance_blockers_and_conservation(self):
        # Turn, AcAd : QcQd = 1 : 3 vs KcKd. 44 possible rivers per deal.
        turn = dict(path=[], board=BOARD[:4], kind="chance", actor=None, actions=[],
                    potBb=2, absoluteReach=.5, frequencies=None,
                    ev=[24/44, 64/44], eq=[12/44, 32/44])
        children = []
        for card in DECK:
            if card in turn["board"]:
                continue
            mass = {"Kc": 0, "Kd": 0, "Ac": 3, "Ad": 3, "Qc": 1, "Qd": 1}.get(card, 4)
            wins = 0 if card in ("Ac", "Ad", "Kh", "Ks") else 4 if card in ("Qh", "Qs") else 1
            eq = [wins/mass, 1-wins/mass] if mass else [None, None]
            children.append(dict(turn, kind="terminal", path=[card], board=turn["board"]+[card],
                                 absoluteReach=.5 * mass / (4 * 44), eq=eq,
                                 ev=[2*q for q in eq] if mass else [None, None]))
        cards = chance(Summaries(turn, *children), [])["cards"]
        by_card = {c["card"]: c for c in cards}
        self.assertAlmostEqual(by_card["Ac"]["probability"], .75 / 44)
        self.assertEqual(by_card["Kc"]["probability"], 0)
        self.assertIsNone(by_card["Kc"]["ev"][0])
        self.assertAlmostEqual(sum(c["probability"] * c["eq"][0] for c in cards
                                   if c["probability"]), 12/44)
        with self.assertRaises(ValueError):
            chance(Summaries(turn, *children[:-1]), [])
        dead = [dict(n, absoluteReach=0, ev=[None]*2, eq=[None]*2) for n in [turn, *children]]
        self.assertTrue(all(c["probability"] is None for c in chance(Summaries(*dead), [])["cards"]))
        json.dumps(cards, allow_nan=False)

    def test_cross_board_support(self):
        a = decision()
        b = decision("5c", absoluteReach=.5, ev=[0, 3], eq=[.25, .75], frequencies=[1, 0])
        c = decision("6c", absoluteReach=.5, ev=[0, 3], eq=[None, None], frequencies=[1, 0])
        d = decision("8c", absoluteReach=0, ev=[None]*2, eq=[None]*2, frequencies=None)
        samples = [(Summaries(n), n["path"], w) for n, w in zip([a, b, c, d], [4, 2, 1, 3])]
        result = aggregate(samples)
        self.assertEqual(result["absoluteReach"], .25)
        self.assertEqual(result["unreachableWeight"], 3)
        self.assertEqual(result["frequencies"], [.8, .2])
        self.assertAlmostEqual(result["ev"][0], .6)
        self.assertEqual(result["eq"][0], .375)
        self.assertAlmostEqual(result["eqr"][0], 1.5/(1.5+.75))
        self.assertEqual(result["coverage"]["eq"][0], dict(
            knownWeight=6, missingWeight=4, knownReachWeight=2, missingReachWeight=.5,
            reachCoverage=.8))
        empty = aggregate(samples[-1:])
        self.assertIsNone(empty["coverage"]["ev"][0]["reachCoverage"])
        self.assertEqual(empty["ev"], [None, None])
        self.assertIsNone(empty["frequencies"])
        json.dumps(result, allow_nan=False)

    def test_zero_equity_and_missing_equity_are_distinct(self):
        # A bluff can win despite having zero equity. Its EV must participate
        # in the pooled numerator, even when the individual EQR is undefined.
        a = decision(eq=[0, 1], ev=[.5, 2.5], actions=["check", "bet-to:100"])
        b = decision("5c", actions=a["actions"])
        c = decision("6c", eq=[None, None], actions=a["actions"])
        report = aggregate([(Summaries(n), n["path"], 1) for n in [a, b, c]])
        self.assertAlmostEqual(report["eqr"][0], 2/1.5)
        self.assertAlmostEqual(report["coverage"]["eqr"][0]["reachCoverage"], 2/3)

    def test_incompatible_inputs(self):
        n = decision()
        a = Summaries(n)
        path = n["path"]
        for other in [Summaries(n, gameId=None), Summaries(n, gameId="other"),
                      Summaries(decision(board=BOARD[:4]+["5c"])),
                      Summaries(decision(actor=1)), Summaries(decision(actions=["call", "fold"]))]:
            with self.assertRaises(ValueError):
                compare(a, other, path)
        for other in [Summaries(n, contextId=None), Summaries(n, contextId="other"),
                      Summaries(n, currency="cbb"), Summaries(decision(actor=1)),
                      Summaries(decision(actions=["call", "fold"]))]:
            with self.assertRaises(ValueError):
                aggregate([(a, path, 1), (other, path, 1)])
        for weight in [0, -1, True, float("inf"), float("nan")]:
            with self.assertRaises(ValueError):
                aggregate([(a, path, weight)])
        child = decision(path=[1])
        with self.assertRaises(ValueError):
            aggregate([(Summaries(decision(path=[], actions=["check", bet]), child), [1], 1)
                       for bet in ["bet-to:100", "bet-to:200"]])


if __name__ == "__main__":
    unittest.main()
