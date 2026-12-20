"""Host validation tests and an opt-in full-tree GPU versus Study FP64 audit."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from game import HERE, Game, Tree
import lock_plan

ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))


def tiny():
    spec = json.loads((HERE / "small.json").read_bytes())
    for street, menus in spec["streetMenus"].items():
        menus[0] = {"bet": "25%,jam" if street == "flop" else "jam", "raise": ""}
        menus[1] = {"bet": "", "raise": ""}
    return spec


def request(path, rows):
    return dict(path=path, kind="manual", reportSha256="a"*64, rows=rows,
                board=["8h", "7d", "2c", *[x for x in path if type(x) is str]],
                actor=0, actions=["check", "bet-to:9000"])


class Validation(unittest.TestCase):
    def setUp(self):
        self.game = Game(tiny())
        self.tree = Tree(self.game)

    def test_sparse_addresses(self):
        self.tree.layouts(self.game.masks, self.game.cards)
        path = [0, 0, "3d", 0, 0, "Ts"]
        r = request(path, {"KdAc": {"check": .4}})
        rules, _ = lock_plan.compile_rules(self.game, self.tree, [r])
        rule = rules[tuple(path)]
        _, pitch, inverse = rule.addresses(self.tree)
        self.assertEqual((pitch, list(inverse)), (1, [65535, 0]))

    def test_rejections(self):
        r = request([0, 0, "3d"], {"KdAc": {"check": .4}})
        for edit in (dict(path=[False, 0, "3d"]), dict(path=[0, 0, "7d"]),
                     dict(actor=1), dict(actions=r["actions"][::-1]), dict(board=[]),
                     dict(rows={"3d4d": {"check": 1}}), dict(rows={"KdAc": {"call": 1}}),
                     dict(rows={"KdAc": {"check": .5, "bet-to:9000": .4}}),
                     dict(rows={"KdAc": {"check": float("nan")}}), dict(kind="response")):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                lock_plan.compile_rules(self.game, self.tree, [r | edit])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            lock_plan.compile_rules(self.game, self.tree, [r, r])


def run(script, *args, ok=True):
    child = subprocess.run([sys.executable, "-B", HERE / script, *args], capture_output=True)
    if child.returncode != (0 if ok else 1):
        raise AssertionError((child.stdout, child.stderr))
    return json.loads(child.stdout)


@unittest.skipUnless(os.getenv("RUN_CUDA") == "1", "requires CUDA and Study NumPy")
class Hardware(unittest.TestCase):
    def test_fp64_replay(self):
        from study import locks, rlp, solve
        from study.evaluate import reports
        with tempfile.TemporaryDirectory(dir=ROOT / "target") as tmp:
            base = Path(tmp)
            source, baseline = base / "input.json", base / "ref.rlp"
            source.write_text(json.dumps(tiny()))
            ref = run("worker.py", "solve", source, baseline, "--rounds", "2")
            manifest = ref["manifestSha256"]
            game, policy = rlp.load(baseline, manifest, max_nodes=60000)
            turn = (0, 0, "2s")
            river = turn + (0, 0, "Ad")
            selected = {tuple(r["path"]): r for r in reports(game, policy)
                        if tuple(r["path"]) in ((), (1,), (2,), turn, river)}

            def frequency(path, target, method=locks.aggregate, **kw):
                report = selected[path]
                delta = (target - report["frequencies"][0])*100
                return method(report, action=0, delta_pp=delta, **kw)

            row = locks.manual(selected[()], {
                "3d4d": {"check": .3},
                "KdAc": {"check": 0., "bet-to:500": 0., "bet-to:9000": 1.},
            })
            cases = [
                [row, frequency((1,), .47), frequency((2,), .31, locks.plan, temperature=.05),
                 locks.manual(selected[turn], {"KdAc": {"check": .4}}),
                 locks.manual(selected[river], {"3d4d": {"check": .66}})],
                [frequency(turn, .41)],
            ]
            for index, req in enumerate(cases):
                path = base / f"locks{index}.json"
                out = base / f"result{index}.rlp"
                path.write_text(json.dumps(dict(format=lock_plan.FORMAT, requests=req,
                                                inputSha256=sha256(source.read_bytes()).hexdigest(),
                                                referenceManifestSha256=manifest)))
                flags = ["--locks", path, "--reference", baseline]
                receipt = run("lock_worker.py", "solve", source, out, *flags,
                              "--rounds", "6", *(["--dcfr"] if index else []))
                pin = receipt["manifestSha256"]
                meta = run("lock_worker.py", "open", out, "--manifest", pin, *flags)
                self.assertEqual(meta["nodeLock"], receipt["nodeLock"])
                self.assertEqual(len(meta["nodeLock"]["frozenAncestors"]), index)
                path.write_bytes(path.read_bytes() + b" ")
                run("lock_worker.py", "open", out, "--manifest", pin, *flags, ok=False)
                _, result = rlp.load(out, pin, max_nodes=60000)
                if not index:
                    self.assertAlmostEqual(result[turn][1, 0], .4, places=6)
                    self.assertAlmostEqual(result[river][0, 0], .66, places=6)
                    self.assertAlmostEqual(result[()][0, 0], .3, places=6)
                    self.assertGreater(abs(result[()][0, 1] - .35), .01)
                else:
                    self.assertLess(abs(result[()] - policy[()]).max(), 1e-6)
                constraints, *_ = solve._compile(game, policy, req, "equilibrium")
                tree = solve._Tree(game)
                ev = [tree.value(result, s) for s in (0, 1)]
                for key, c in (("restricted", constraints), ("unlocked", None)):
                    exact = solve._audit(tree, result, c, ev)
                    actual = meta["nodeLock"][key]
                    error = max(abs(x - y) for name in ("evBb", "brBb")
                                for x, y in zip(exact[name], actual[name]))
                    print(meta["algorithm"], key, "max absolute EV/BR error (bb)", error)
                    self.assertLess(error, 5e-5)


if __name__ == "__main__":
    unittest.main()
