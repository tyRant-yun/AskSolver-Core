"""Independent small-deal checks for the study producer."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from study.evaluate import reports
from study.rlp import _reader, from_spec, load, W4


TURN = (0, 0, "9s")
RIVER = TURN + (0, 0, "4c")


def spot(bet=""):
    menus = {street: [{"bet": "", "raise": ""} for _ in range(2)]
             for street in ("flop", "turn", "river")}
    menus["river"][0]["bet"] = bet
    return dict(format="riverline-resident-flop/1", board=["2c", "7d", "Jh"],
                pot=200, stack=400, minBet=100,
                ranges=[{"AcAd": 1}, {"KcKd": 1}], streetMenus=menus)


class StudyEvaluation(unittest.TestCase):
    def test_counterfactual_and_blockers(self):
        spec = spot("jam")
        spec["ranges"] = [{"AcAd": 1, "QcQd": .5, "9sAs": 1}, {"KcKd": 1, "AcKh": .5}]
        game, policy = from_spec(spec, RIVER)
        policy[()][:] = [1, 0]  # every hand checks
        policy[(1,)][:] = [0, 1]  # every hand would call
        nodes = {tuple(r["path"]): r for r in reports(game, policy)}
        root = nodes[()]
        rows = {row["combo"]: row for row in root["rows"][0]}
        self.assertEqual(rows["AcAd"]["actionEv"], [2, 6])
        self.assertEqual(rows["AcAd"]["opponentMass"], 1)
        self.assertEqual(rows["QcQd"]["jointMass"], .75)
        np.testing.assert_allclose(rows["QcQd"]["actionEv"], [2/3, -2/3])
        self.assertIsNone(rows["9sAs"]["strategy"])
        self.assertIsNone(rows["9sAs"]["ev"])
        np.testing.assert_allclose(root["ev"], [10/7, 4/7])
        self.assertEqual(nodes[(1,)]["absoluteReach"], 0)
        self.assertEqual(nodes[(1,)]["rows"][1][0]["strategy"], [0, 1])
        self.assertIsNone(nodes[(1,)]["rows"][1][0]["actionEv"])

    def test_turn_has_two_losing_outs(self):
        game, policy = from_spec(spot(), TURN)
        nodes = {tuple(r["path"]): r for r in reports(game, policy)}
        self.assertAlmostEqual(game.source["absoluteReach"], 1/45)
        self.assertAlmostEqual(nodes[()]["eq"][0], 42/44)
        self.assertAlmostEqual(nodes[()]["ev"][0], 2 * 42/44)
        self.assertAlmostEqual(sum(r["absoluteReach"] for p, r in nodes.items() if len(p) == 3), 1)
        self.assertEqual(nodes[(0, 0, "Kc")]["absoluteReach"], 0)
        self.assertEqual(nodes[(0, 0, "Ad")]["absoluteReach"], 0)

    def test_unmatched_chips_and_refund(self):
        game, policy = from_spec(spot("50%"), RIVER + (1,))
        self.assertEqual(game.root.actions, ("fold", "call", "raise-to:400"))
        self.assertEqual(game.root.paid, (1, 0))
        nodes = {tuple(r["path"]): r for r in reports(game, policy)}
        self.assertEqual(nodes[()]["potBb"], 3)
        self.assertEqual(nodes[()]["rows"][1][0]["actionEv"][:2], [0, -1])
        self.assertEqual(nodes[(0,)]["ev"], [2, 0])
        self.assertEqual(nodes[(0,)]["potBb"], 2)
        np.testing.assert_allclose(nodes[(2,)]["rows"][0][0]["actionEv"], [0, 7],
                                   atol=1e-14, rtol=0)

    def test_split_and_limits(self):
        spec = spot()
        spec["board"] = ["2s", "3s", "4s"]
        path = (0, 0, "5s", 0, 0, "As")
        nodes = list(reports(*from_spec(spec, path)))
        self.assertEqual(nodes[-1]["eq"], [.5, .5])
        for prefix in ((False,), (0, 0, "3s"), path + (1,)):
            with self.assertRaises(ValueError):
                from_spec(spec, prefix)
        with self.assertRaisesRegex(ValueError, "7206 nodes"):
            from_spec(spec, max_nodes=7205)
        with self.assertRaisesRegex(ValueError, "pair cells"):
            from_spec(spec, path, max_cells=2)

    def test_verified_policy_and_full_bank_authentication(self):
        # Produce a deterministic host fixture in the worker wire format.
        reader = _reader(None)
        spec = spot("jam")
        spec["ranges"][0]["9sAs"] = 1
        raw = reader.Game(spec)
        tree = reader.Tree(raw)
        tree.layouts(raw.masks, raw.cards)
        data = json.dumps(spec)
        summary = dict(inputSha256=sha256(data.encode()).hexdigest(), algorithm=reader.DCFR,
                       publicNodes=tree.nodes, handCounts=raw.widths, fp32TableBytes=tree.state,
                       gpu=dict(rounds=2, nodes=tree.nodes), memory=dict(resident_samples=1),
                       policyValidated=True, quality="not-evaluated", contextVerified=True)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "worker.rlp"
            banks = []
            with path.open("wb") as fp:
                for n in reader.bank_sizes(tree):
                    bank = np.arange(1, n+1, dtype="<f4").tobytes()
                    banks.append(sha256(bank).hexdigest())
                    fp.write(bank)
                manifest = dict(format=reader.FORMAT, outcome="complete", input=data,
                                banks=banks, summary=summary)
                digest = reader.write_manifest(fp, json.dumps(manifest).encode())
            game, policy = load(path, digest, RIVER)
            with path.open("rb") as fp:
                steps = [dict(kind="action", index=s) if type(s) is int else
                         dict(kind="deal", card=s) for s in RIVER]
                expected = reader.query(fp, raw, tree, steps, 0)
            np.testing.assert_allclose(policy[()][1], expected["rows"][1]["strategy"])
            self.assertAlmostEqual(game.source["absoluteReach"], expected["absoluteReach"])
            with self.assertRaises(ValueError):
                load(path, digest, RIVER, algorithm=W4)
            with path.open("r+b") as fp:
                fp.write(b"X")
            with self.assertRaisesRegex(ValueError, "bank checksum"):
                load(path, digest, RIVER)
