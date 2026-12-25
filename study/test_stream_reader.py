"""S2 query contract. Run with python -B -S -m unittest study.test_stream_reader."""
from array import array
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from cuda.worker import game

from . import reports
from .stream_reader import StreamStudy


def _spec():
    empty = {"bet": "", "raise": ""}
    return dict(format=game.VERSION, board=["2c", "7d", "Jh"], pot=200, stack=300,
                minBet=100, ranges=[{"3c4c": 1, "AcAd": .5},
                                    {"3c4c": .25, "KdKc": 1, "AcAh": .75}],
                streetMenus={"flop": [{"bet": "50%", "raise": ""},
                                      {"bet": "", "raise": "2x"}],
                             "turn": [empty, empty], "river": [empty, empty]})


class _Planes:
    """Virtual FP32 planes. Only explicitly requested slices are allocated."""

    def __init__(self, spec):
        self.meta = dict(spec=spec, gameId="game", contextId="context", currency="bb")
        tree = game.Tree(game.Game(spec))
        self.nodes = tree.nodes
        self.sizes = {}
        for g in range(50):
            part = int(g != 0)
            count = len(tree.group if g else tree.trunk)
            self.sizes[g, "values"] = count * 2 * sum(tree.widths)
            self.sizes[g, "strategies"] = self.sizes[g, "action_ev"] = tree.units[part]
        self.slices = {}
        self.reads = []
        self.closed = self.verified = False

    def size(self, group, section):
        return self.sizes[group, section]

    def read(self, group, section, start, count):
        key = group, section, start
        self.reads.append((*key, count))
        if key in self.slices:
            return array("f", self.slices[key])
        return array("f", [.5]) * count

    def close(self):
        self.closed = True

    def verify(self):
        self.verified = True
        return True


def _open(planes):
    with patch("study.stream_reader.Blocks", return_value=planes):
        return StreamStudy("stub", "digest")


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.planes = _Planes(_spec())
        self.planes.slices.update({
            (0, "strategies", 0): [3, 0, 1, 4, 0, 0],
            (0, "values", 0): [1, 2, 3, 4, 5, 0, 1, .25, .5, .75],
            (0, "action_ev", 0): [-1, 2, 3, 4, 5, 6],
        })

    def test_joint_weighted_summary_and_actions(self):
        with _open(self.planes) as db:
            self.assertFalse(self.planes.reads)
            root = reports.node(db, [])
            # 3c4c blocks the identical hand and AcAd blocks AcAh.
            self.assertEqual(root["actions"], ["check", "bet-to:100", "bet-to:300"])
            self.assertEqual(root["frequencies"], [21/38, 17/38, 0])
            self.assertEqual(root["ev"], [24/19, (3/8 + 4*1.5 + 5*.75) / 2.375])
            self.assertEqual(root["eq"][0], 5/19)
            self.assertEqual(root["absoluteReach"], 1)
            self.assertEqual(len(self.planes.reads), 2)
            other = db.page((), 1)["rows"]
            self.assertEqual([r["opponentMass"] for r in other], [.5, 1.5, 1])
            self.assertTrue(all(r["strategy"] is r["actionEv"] is None for r in other))
            self.assertEqual(len(self.planes.reads), 2)
            hand = reports.hand(db, (), 0, "4c3c")
            self.assertEqual(hand["strategy"], [.75, .25, 0])
            self.assertEqual(hand["actionEv"], [-1, 3, 5])
            hand["strategy"].clear()
            root["board"].clear()
            self.assertEqual(db.summary(())["board"], _spec()["board"])
            self.assertEqual(db.page([], 0)["rows"][0]["strategy"], [.75, .25, 0])
            self.assertEqual(len(self.planes.reads), 3)
            self.assertTrue(db.verify() and self.planes.verified)
        self.assertTrue(self.planes.closed)
        db.close()
        for query in (db.verify, lambda: db.page([], 0), lambda: db.children([])):
            with self.assertRaises(ValueError):
                query()

    def test_chance_blockers_and_zero_reach(self):
        with _open(self.planes) as db:
            turns = reports.chance(db, [0, 0])["cards"]
            self.assertEqual(len(turns), 49)
            self.assertAlmostEqual(sum(c["probability"] for c in turns), 1)
            dead = db.page([0, 0, "3c"], 0)
            self.assertEqual(dead["absoluteReach"], 0)
            self.assertIsNone(dead["frequencies"])
            self.assertEqual(dead["ev"], [None, None])
            blocked, legal = dead["rows"]
            self.assertEqual((blocked["opponentMass"], blocked["reach"]), (0, 0))
            self.assertIsNone(blocked["strategy"])
            self.assertEqual(legal["strategy"], [.5, .5])
            self.assertEqual(legal["opponentMass"], .5)
            self.assertIsNone(legal["actionEv"])
            self.assertIsNone(legal["eq"])
            self.assertEqual(db.summary([2])["absoluteReach"], 0)
            self.assertIsNone(db.summary([2])["frequencies"])
            # Of the four possible opponent actions facing 100, only call continues here.
            turn = db.summary([1, 1, "Ac"])
            self.assertAlmostEqual(turn["absoluteReach"], .25 * .25 / 2.375 / 45)
            self.assertEqual(turn["potBb"], 4)
            self.assertEqual(len(reports.chance(db, [0, 0, "2h", 0, 0])["cards"]), 48)

    def test_chance_menu_preserves_probabilities_without_child_or_value_reads(self):
        # CI always exercises the navigation path, not only optional archives.
        # Fresh caches for known flop/turn parents and blocked unreachable turn.
        for path in ([0, 0], [0, 0, "2h", 0, 0], [0, 0, "3c", 0, 0]):
            with self.subTest(path=path), _open(self.planes) as db:
                self.planes.reads.clear()
                menu = reports.chance_menu(db, path)
                parent_group = db._position(tuple(path)).group
                self.assertTrue(self.planes.reads)
                self.assertTrue(all(section == "strategies" and group in (0, parent_group)
                                    for group, section, _, _ in self.planes.reads))
                first_reads = list(self.planes.reads)
                self.assertEqual(reports.chance_menu(db, path), menu)
                self.assertEqual(self.planes.reads, first_reads)
                full = reports.chance(db, path)
                self.assertEqual(menu["absoluteReach"], full["node"]["absoluteReach"])
                self.assertEqual(menu["probabilityStatus"],
                                 "known" if menu["absoluteReach"] else "unreachable")
                self.assertTrue(any(section == "values" for _, section, _, _ in self.planes.reads))
                for actual, expected in zip(menu["cards"], full["cards"], strict=True):
                    self.assertEqual(actual["card"], expected["card"])
                    self.assertEqual(set(actual), {"card", "probability"})
                    self.assertTrue({"ev", "eq", "absoluteReach"} <= set(expected))
                    if expected["probability"] is None:
                        self.assertIsNone(actual["probability"])
                    else:
                        self.assertAlmostEqual(actual["probability"], expected["probability"], places=12)
                if menu["probabilityStatus"] == "known":
                    self.assertTrue(any(c["probability"] == 0 for c in menu["cards"]))

    def test_physical_river_index_and_seat_stride(self):
        # Turn 2h is the second group. After removing 2h, 2s is the second
        # river. The first check/check runout has 9 nodes and 20 action cells.
        self.planes.slices.update({
            (2, "values", (3 + 9) * 10): [2, 1, 0, 4, 5, 1, 0, 0, .25, .75],
            (2, "strategies", 10 + 20): [.25, .5, .75, .5],
            (2, "action_ev", 10 + 20): [-2, 1, 3, 2],
            (2, "action_ev", 10 + 20 + 4): [0, 1, 2, 3, 4, 5],
        })
        with _open(self.planes) as db:
            path = (0, 0, "2h", 0, 0, "2s")
            river = db.page(path, 0)
            self.assertEqual(river["frequencies"], [.25, .75])
            self.assertEqual(river["rows"][0]["actionEv"], [-2, 3])
            self.assertEqual(river["rows"][0]["ev"], 2)
            self.assertEqual(river["rows"][0]["eq"], 1)
            self.assertEqual(river["absoluteReach"], .375 * .4375 / 2.375 / 1980)
            response = db.page(path + (0,), 1)
            self.assertEqual(response["rows"][2]["actionEv"], [2, 5])
            self.assertEqual(response["rows"][2]["opponentMass"], .375 * .25)
            self.assertEqual(db.summary(path + (0, 0))["kind"], "terminal")

    def test_raise_refund_and_all_in(self):
        with _open(self.planes) as db:
            self.assertEqual(db.summary([1])["actions"],
                             ["fold", "call", "raise-to:200", "raise-to:300"])
            self.assertEqual(db.summary([1, 2])["potBb"], 5)
            fold = db.page([1, 2, 0], 0)
            self.assertEqual(fold["potBb"], 4)
            self.assertEqual(fold["eq"], [None, None])
            self.assertIsNone(fold["rows"][0]["eq"])
            self.assertEqual(db.children(fold["path"]), [])
            runout = db.summary([1, 3, 1, "2h", "2s"])
            self.assertEqual((runout["kind"], runout["potBb"]), ("terminal", 8))
            self.assertEqual(runout["eq"], [.5, .5])

    def test_blocker_cancellation_and_untrained_rows(self):
        spec = _spec()
        spec["ranges"] = [{"3c4c": 1, "AcAd": 1},
                          {"3cAc": .1, "4cAd": .2, "4cKd": 1e-18}]
        planes = _Planes(spec)
        planes.slices[0, "strategies", 0] = [0] * 6
        with _open(planes) as db:
            dead, live = db.page([], 0)["rows"]
            self.assertEqual(dead["opponentMass"], 0)
            self.assertIsNone(dead["ev"])
            self.assertEqual(live["opponentMass"], 1e-18)
            self.assertEqual(live["strategy"], [1/3] * 3)
            self.assertAlmostEqual(db.summary([0])["absoluteReach"], 1/3)

    def test_invalid_requests_and_planes(self):
        with _open(self.planes) as db:
            db.summary([0])
            for path in ([True], [0.], [-1], [3], ["3d"], [0, 0, 0], [0, 0, "Jh"],
                         [0, 0, "2h", 0, 0, "2h"], [1, 0, 0], [[]], None):
                with self.assertRaises(ValueError):
                    db.summary(path)
            for seat, start in ((-1, 0), (True, 0), (0, -1), (0, False)):
                with self.assertRaises(ValueError):
                    db.page([], seat, start)
        self.planes.slices[0, "strategies", 0][0] = -1
        with _open(self.planes) as db, self.assertRaises(ValueError):
            db.summary([])
        self.planes.closed = False
        self.planes.sizes[49, "action_ev"] += 1
        with self.assertRaises(ValueError):
            _open(self.planes)
        self.assertTrue(self.planes.closed)

    def test_million_node_paging(self):
        spec = json.loads((Path(__file__).resolve().parents[1] /
                           "benchmarks/tts/w4/results/8h7d2c.json").read_text())
        planes = _Planes(spec)
        self.assertGreater(planes.nodes, 1_000_000)
        with _open(planes) as db:
            path = [0, 0, "As", 0, 0, "Ah"]
            page = db.page(path, 0, 99)
            self.assertEqual((page["total"], len(page["rows"])), (671, 100))
            self.assertEqual(len(db.page(path, 0, 670)["rows"]), 1)
            self.assertFalse(db.page(path, 1, 451)["rows"])
            self.assertEqual(len(planes.reads), 7)  # five policies, values, action EV
            json.dumps(page, allow_nan=False)
