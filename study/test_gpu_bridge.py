"""CPU-only checks for the Study -> GPU lock file handoff."""
from contextlib import redirect_stderr
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from cuda.worker.game import Game, Tree
from . import blocks, gpu_bridge, store, stream
from .test_store import fixture


PREFIX = [0, 0, "9s", 0, 0, "4c"]
EXAMPLES = Path(__file__).with_name("examples")


class Bridge(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.archive = self.folder / "window.study"
        self.output = self.folder / "locks.json"
        self.rules = self.folder / "rules.json"

    def window(self):
        reports = fixture()
        for report in reports:
            # Both seats span more than one page, including an unreachable hand.
            report["rows"][1] = [dict(row, strategy=None, actionEv=None)
                                 for row in report["rows"][0]]
        source = dict(inputSha256="a"*64, manifestSha256="b"*64, rounds=20,
                      prefix=PREFIX, sourceBoard=reports[0]["board"][:3])
        meta = dict(provenance=source, mode="fixed-policy", referenceRounds=0,
                    rounds=0, rules=[], constraints=[], quality={})
        digest = store.write(self.archive, meta, reports)
        return digest, reports[0]

    def cli(self, digest):
        args = ["study.gpu_bridge", str(self.archive), digest, str(self.rules), str(self.output)]
        with patch("sys.argv", args), redirect_stderr(StringIO()):
            gpu_bridge.main()

    def test_cli_rebases_before_hashing_both_seats(self):
        digest, report = self.window()
        hand = report["rows"][0][-1]["combo"]
        rows = {hand: {"check": .3}}
        self.rules.write_text(json.dumps([dict(path=[], kind="manual", rows=rows)]))
        with self.assertRaises(SystemExit):
            self.cli("b"*64)  # the RLP digest cannot open the Study
        self.assertFalse(self.output.exists())
        self.cli(digest)
        data = self.output.read_bytes()
        report["path"] = PREFIX
        raw = json.dumps(report, sort_keys=True, separators=(",", ":")).encode()
        expected = dict(path=PREFIX, kind="manual", rows=rows, actor=0, board=report["board"],
                        actions=report["actions"], reportSha256=sha256(raw).hexdigest())
        self.assertEqual(json.loads(data), dict(format="riverline-gpu-locks/1",
                         inputSha256="a"*64, referenceManifestSha256="b"*64,
                         requests=[expected]))
        with self.assertRaises(SystemExit):
            self.cli(digest)
        self.assertEqual(data, self.output.read_bytes())

    def test_rejects_mixed_sources_and_bad_rules(self):
        digest, _ = self.window()
        rule = dict(path=[], kind="aggregate", action=0, deltaPp=5)
        with store.open_study(self.archive, digest) as db:
            for change in (dict(mode="response"), dict(referenceRounds=1), dict(rounds=1),
                           dict(rules=[rule]), dict(constraints=[{}]), dict(quality={"solution": {}})):
                with self.subTest(change=change), patch.dict(db.meta, change), self.assertRaises(ValueError):
                    gpu_bridge.compile_locks(db, [rule])
            source = db.meta["provenance"]
            for change in (dict(inputSha256="A"*64), dict(manifestSha256=None),
                           dict(algorithm="uniform"), dict(prefix=[False]), dict(prefix=[])):
                with self.subTest(change=change), patch.dict(source, change), self.assertRaises(ValueError):
                    gpu_bridge.compile_locks(db, [rule])
            for rules in ([], [rule, rule], [dict(rule, path=[0])], [dict(rule, path=[True])],
                          [dict(rule, temperature=.5)], [dict(rule, deltaPp=100)]):
                with self.subTest(rules=rules), self.assertRaises(ValueError):
                    gpu_bridge.compile_locks(db, rules)
        self.rules.write_text('[{"path": [], "path": [], "kind": "aggregate", "action": 0, "deltaPp": 5}]')
        with self.assertRaises(SystemExit):
            self.cli(digest)
        self.assertFalse(self.output.exists())

    def test_full_tree_frequency_rules(self):
        # Uniform strategy planes and tied action EVs, no DLL or GPU needed.
        raw = (EXAMPLES / "river.json").read_bytes()
        game = Game(json.loads(raw))
        tree = Tree(game)
        meta = stream._meta(game, tree, dict(inputSha256=sha256(raw).hexdigest(),
                            manifestSha256="c"*64, gpu=dict(rounds=20), algorithm="fixture"))
        banks = [[np.full(shape, .5, dtype="<f4") for shape in shapes]
                 for shapes in stream._shapes(tree)]
        groups = ((g, *banks[bool(g)]) for g in blocks.GROUPS)
        digest = blocks.write(self.archive, meta, groups)
        ev, = json.loads((EXAMPLES / "overfold.json").read_bytes())
        ev["path"] = PREFIX + [1]
        aggregate = dict(path=PREFIX, kind="aggregate", action=0, deltaPp=-10)
        with store.open_study(self.archive, digest) as db:
            result = gpu_bridge.compile_locks(db, [ev, aggregate])
            plan, target = result["requests"]
            self.assertEqual(result["inputSha256"], sha256(raw).hexdigest())
            self.assertEqual((plan["path"], plan["kind"]), (PREFIX + [1], "plan"))
            self.assertEqual(len(plan["rows"]), game.widths[1])
            for row in plan["rows"].values():
                self.assertAlmostEqual(row["fold"], .6)
            self.assertEqual((target["path"], target["action"], target["target"]),
                             (PREFIX, "check", .4))
            self.assertNotIn("rows", target)
            ancestor = dict(path=[], kind="manual", rows={"AcAd": {"check": 1}})
            with self.assertRaisesRegex(ValueError, "ancestor"):
                gpu_bridge.compile_locks(db, [aggregate, ancestor])


if __name__ == "__main__":
    unittest.main()
