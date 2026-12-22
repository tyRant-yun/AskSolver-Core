"""Production DCFR layout, negative controls and opt-in hardware round trip."""
from array import array
from hashlib import sha256
import json
from math import nextafter
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import audit
import discount
import e6m9
from game import DCFR, Game, HERE, STREETS, Tree, VERSION
import lock_plan
import resident_layout as layout


def fixture():
    return dict(format=VERSION, board=["2s", "7s", "Jh"], pot=200, stack=500, minBet=100,
                ranges=[{"AcKc": .6, "AdKd": .6, "QsTs": .3},
                        {"AcQc": .7, "AdQd": .7, "KsTs": .4, "AsQs": .2}],
                streetMenus={st: [{"bet": "50%", "raise": ""},
                                  {"bet": "jam", "raise": ""}] for st in STREETS})


class LayoutTests(unittest.TestCase):
    def test_auto_compact_accounts_for_actual_savings(self):
        for shared in (True, False):
            spec = fixture()
            if not shared:
                spec["ranges"][0]["AdKd"] = .600000001
            g = Game(spec)
            old = layout.prepare(g, Tree(g), True, True, auto_layout=True)
            t = Tree(g)
            train = layout.prepare(g, t, True, True, auto_layout=True, auto_compact=True)
            info = layout.description(t, train, True, True)
            self.assertEqual("riverHandMapping" in info, shared)
            self.assertEqual(old.estimate - train.estimate, train.selection["netBytesSaved"])
            self.assertEqual(old.estimate > train.estimate, shared)
            layout.validate(g, Tree(g), dict(algorithm=e6m9.ALGORITHM, trainingLayout=info,
                                            estimatedGpuBufferBytes=train.estimate,
                                            gpu=dict(state_bytes=train.state)))

    def test_auto_layout_respects_weighted_symmetry(self):
        spec = fixture()
        for shared in (True, False):
            if not shared:
                spec["ranges"][0]["AdKd"] = .5
            g = Game(spec)
            t = Tree(g)
            train = layout.prepare(g, t, True, True, auto_layout=True)
            info = layout.description(t, train, True, True)
            self.assertEqual(info["propagation"], "parent-fused/1")
            self.assertEqual("riverMapping" in info, shared)
            self.assertEqual("frontierBatches" in info, shared)
            layout.validate(g, Tree(g), dict(algorithm=e6m9.ALGORITHM, trainingLayout=info,
                                            estimatedGpuBufferBytes=train.estimate,
                                            gpu=dict(state_bytes=train.state)))

    def test_physical_separation_and_identity(self):
        g = Game(fixture())
        for iso in (False, True):
            for compact in (False, True):
                physical = Tree(g)
                original = physical.state
                train = layout.prepare(g, physical, iso, compact)
                info = layout.description(physical, train, iso, compact)
                self.assertEqual(len(physical.infos), 49)
                self.assertEqual(original, 8 * sum(audit.bank_sizes(physical)))
                self.assertEqual(original, 2 * info["physicalPolicyBytes"])
                self.assertEqual(len(train.infos), 36 if iso else 49)
                size = sum((max(1, (r[0]+1)//2) if compact else r[0]) for r in train.infos)
                self.assertEqual(train.state, 8*(size + train.units[0]))
                if iso or compact:
                    summary = dict(algorithm=e6m9.ALGORITHM if compact else DCFR,
                                   trainingLayout=info, estimatedGpuBufferBytes=train.estimate,
                                   gpu=dict(state_bytes=train.state))
                    layout.validate(g, Tree(g), summary)
                    info["turnGroups"] -= 1
                    with self.assertRaises(ValueError):
                        layout.validate(g, Tree(g), summary)

    def test_batches_are_disjoint(self):
        g = Game(fixture())
        t = layout.prepare(g, Tree(g), True, True)
        other = layout.prepare(g, Tree(g), True, True, True)
        self.assertGreater(len(other.batches), 1)
        self.assertEqual(t.state, other.state)
        self.assertLess(other.workspace, t.workspace)
        self.assertEqual(t.workspace-other.workspace, t.estimate-other.estimate)
        self.assertEqual([x for _, _, part in other.batches for x in part], t.frontier)
        self.assertEqual(sum(hi-lo for lo, hi, _ in other.batches), len(t.group))

    def test_raw_weight_asymmetry(self):
        for seat in (0, 1):
            spec = fixture()
            side = spec["ranges"][seat]
            hand = next(iter(side))
            side[hand] = nextafter(side[hand], 0)
            g = Game(spec)
            t = layout.prepare(g, Tree(g), True, False)
            self.assertFalse(hasattr(t, "sharing"))
            self.assertEqual(len(t.infos), 49)

    def test_square_discount_and_padding(self):
        for path in (HERE / "kernels").glob("*.ptx"):
            code = e6m9.image(path)
            if path.stem == "packed":
                self.assertEqual(code.count(b"st.global.u16 "), 2)
                self.assertEqual(code.count(b"mul.rn.f32 %f14,%f14,%f14;"), 1)
                self.assertIn(b"@%overflow trap;", code)
            else:
                self.assertEqual(code, discount.image(path))
        codes = array("H", [0, 1, 32769, 65535]).tobytes()
        self.assertEqual(list(e6m9.decode(codes, 3)), [0., 2**-39, -2**-39])
        with self.assertRaises(ValueError):
            e6m9.decode(codes[:4], 3)

    def test_opt_in(self):
        for flag in ("--turn-iso", "--e6m9"):
            p = subprocess.run([sys.executable, "-B", HERE/"worker.py", "plan",
                                HERE/"small.json", flag], capture_output=True)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("require --dcfr", json.loads(p.stdout)["message"])

    @unittest.skipUnless(os.getenv("RUN_CUDA") == "1", "requires CUDA and Study")
    def test_four_paths(self):
        from study import stream, store
        with TemporaryDirectory() as folder:
            path = Path(folder)
            spec = path / "input.json"
            spec.write_text(json.dumps(fixture()))
            combined = ["--turn-iso", "--e6m9"]
            for k, flags in enumerate(([], ["--turn-iso"], ["--e6m9"], combined,
                                       [*combined, "--frontier-batches"])):
                out = path / f"{k}.rlp"
                result = subprocess.run([sys.executable, "-B", HERE/"worker.py", "solve",
                                         spec, out, "--dcfr", "--rounds", "8", *flags],
                                        capture_output=True)
                self.assertEqual(result.returncode, 0, (result.stdout, result.stderr))
                row = json.loads(result.stdout)
                if k in (3, 4):
                    payload = out.read_bytes()[:row["trainingLayout"]["physicalPolicyBytes"]]
                    if k == 3:
                        expected = payload
                    else:
                        self.assertEqual(payload, expected)
                pin = row["manifestSha256"]
                with out.open("rb") as fp:
                    _, tree, algorithm = lock_plan.reference(fp, pin, sha256(spec.read_bytes()).hexdigest())
                    self.assertEqual(algorithm, row["algorithm"])
                    self.assertEqual(len(tree.infos), 49)
                study = path / f"{k}.rls"
                receipt = stream.produce(out, pin, study, mode="full", verify_quality=True)
                q = receipt["quality"]
                for key, x in zip(("bb_ev", "sb_ev", "bb_br", "sb_br"), q["evBb"] + q["brBb"]):
                    self.assertAlmostEqual(row["gpu"][key], x, delta=.0002)
                with store.open_study(study, receipt["manifestSha256"]) as db:
                    self.assertTrue(db.verify())
                    for card in ("3c", "3d"):
                        self.assertTrue(db.page([0, 0, card, 0, 0, "4s"], 0)["rows"])


if __name__ == "__main__":
    unittest.main()
