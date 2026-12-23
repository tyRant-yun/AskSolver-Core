"""Public checks. Set RUN_CUDA=1 for the destructive-to-own-child interrupt tests."""

import ctypes
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import unittest
from array import array
from decimal import ROUND_HALF_UP, Decimal
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from build import DLL
from fixtures import menus, public
from game import CAPPED_VERSION, DECK, HERE, STREETS, VERSION, Game, Tree, loads
from worker import checkpoint_schedule, run_checkpoints

sys.path.insert(0, str(HERE.parents[1] / "tests/oracle"))
from exact import strength


def tiny():
    return dict(
        format=VERSION,
        board=["8h", "7d", "2c"],
        pot=2000,
        stack=9000,
        minBet=100,
        ranges=[{"KdAc": 0.25, "3d4d": 1}, {"AhJs": 1, "5c6c": 0.3, "4d3d": 0.1}],
        streetMenus=menus(
            [
                [("33%,75%", "60%")] * 2,
                [("50%,75%", "60%")] * 2,
                [("33%,75%", "60%"), ("75%,100%", "60%")],
            ]
        ),
    )


def oracle(test, spec, t):
    """Rebuild each legal amount independently, using remaining stack and Decimal."""
    nodes = t.trunk + t.group
    seen = set()

    def visit(i, st, pot, stack, seat=0, high=0, own=0, raised=0):
        test.assertNotIn(i, seen)
        seen.add(i)
        node = nodes[i]
        if node.kind == "c":
            test.assertLess(st, 2)
            test.assertEqual(len(node.edges), 1 if st == 0 else 48)
            test.assertEqual(node.amount, pot)
            for _, j in node.edges:
                visit(j, st + 1, pot, stack)
            return
        if node.kind == "s":
            test.assertEqual((st, node.amount), (2, pot / 2))
            return
        test.assertEqual((node.kind, node.amount, node.seat), ("d", pot, seat))
        config = spec["streetMenus"][STREETS[st]][seat]
        stack_left = stack - high
        matched = pot + 2 * high
        legal = set()
        if stack_left > 0:
            if Decimal(stack_left) / matched <= Decimal("1.5"):
                legal.add(stack)
            for token in config["raise" if high else "bet"].split(","):
                if token == "jam":
                    legal.add(stack)
                elif token and (not high or raised < spec.get("raiseCaps", {}).get(STREETS[st], 1)):
                    val = Decimal(token[:-1])
                    target = (
                        high * val
                        if token.endswith("x")
                        else high + matched * val / 100
                    )
                    to = int(target.quantize(1, ROUND_HALF_UP))
                    if to >= stack or to - high >= (
                        high - own if high else spec["minBet"]
                    ):
                        legal.add(min(stack, to))
        expected = ([-2, -1] if high else [0]) + sorted(legal)
        test.assertEqual([a for a, _ in node.edges], expected)
        for a, j in node.edges:
            if a == -2:
                test.assertNotIn(j, seen)
                seen.add(j)
                f = nodes[j]
                test.assertEqual((f.kind, f.seat, f.amount), ("f", seat, pot / 2 + own))
            elif a == -1 or (a == 0 and seat):
                visit(j, st, matched, stack_left)
            elif a == 0:
                visit(j, st, pot, stack, 1)
            else:
                visit(j, st, pot, stack, 1 - seat, a, high, raised + int(high > 0))

    visit(0, 0, spec["pot"], spec["stack"])
    test.assertEqual(len(seen), len(nodes))


class Rules(unittest.TestCase):
    def test_turn_arena_cannot_overwrite_either_trunk(self):
        # For each role, the trunk is live while the first turn group writes.
        for widths in ([730, 1004], [1004, 730], [5, 5], [1, 1176], [1176, 1]):
            g = Game(tiny())
            g.widths = widths  # shape-only census, no hand maps
            tree = Tree(g)
            stride = tree.ntrunk * max(widths)
            starts = [(i + role) * stride for role in (0, 2) for i in tree.reach_lanes]
            self.assertEqual(len(set(starts)), 4)
            end = max(x + tree.ntrunk * w for x, w in zip(starts, widths * 2))
            for start, w in zip(starts, widths * 2):
                self.assertGreaterEqual(start + (tree.ntrunk + tree.pad) * w, end)
                self.assertLessEqual(start + tree.n * w, tree.reach_words)

    def test_public_trees(self):
        for spec, count in [(tiny(), 2348076), (public(), 2628007)]:
            g = Game(spec)
            t = Tree(g)
            self.assertEqual(t.nodes, count)
            oracle(self, spec, t)
            t.layouts(g.masks, g.cards)
            self.assertEqual(sum(n for n, *_ in t.infos) + t.units[0], t.state // 8)

    def test_street_raise_caps(self):
        spec = dict(tiny(), format=CAPPED_VERSION, pot=400, stack=50000,
                    raiseCaps=dict(flop=4, turn=2, river=0),
                    streetMenus=menus([[("25%", "2x"), ("", "2x")]] * 3))
        g = Game(spec)
        tree = Tree(g)
        oracle(self, spec, tree)
        node = tree.trunk[0]
        for to in (100, 200, 400, 800, 1600):
            node = tree.trunk[dict(node.edges)[to]]
        self.assertEqual([a for a, _ in node.edges], [-2, -1])
        self.assertEqual(g.targets(1, 0, 400, 200, 100, 1), [400])
        self.assertEqual(g.targets(1, 1, 400, 400, 200, 2), [])
        self.assertEqual(g.targets(2, 1, 400, 100, 100, 0), [])
        # An independent short jam is legal even at the cap, never after a jam.
        g.stack = 450
        self.assertEqual(g.targets(1, 1, 400, 400, 200, 2), [450])
        self.assertEqual(g.targets(1, 0, 400, 450, 50, 2), [])
        for bad in (-1, 5, 2.5, True, "2"):
            with self.subTest(cap=bad), self.assertRaises(ValueError):
                Game(dict(spec, raiseCaps=dict(spec["raiseCaps"], flop=bad)))
        with self.assertRaises(ValueError):
            Game(dict(spec, format=VERSION))
        with self.assertRaises(ValueError):
            Game(dict(tiny(), format=CAPPED_VERSION))
        with self.assertRaises(ValueError):
            Game(dict(spec, raiseCaps=dict(flop=2, turn=1)))

    def test_short_jam_and_cap(self):
        g = Game(tiny())
        self.assertEqual(g.targets(0, 1, 2000, 660, 660, False), [2652])
        self.assertEqual(g.targets(0, 0, 2000, 2652, 1992, True), [9000])
        self.assertEqual(g.targets(0, 1, 2000, 9000, 6348, True), [])
        self.assertEqual(g.targets(0, 0, 5000, 0, 100, False), [1650, 3750, 7500])
        self.assertEqual(g.targets(0, 0, 4998, 0, 100, False), [1649, 3749])
        g.stack = 1000
        self.assertEqual(g.targets(0, 1, 2000, 660, 660, False), [1000])
        g.stack = 75
        self.assertEqual(g.targets(0, 0, 2000, 0, 100, False), [75])

    def test_rejections(self):
        with self.assertRaises(ValueError):
            loads('{"a":1,"a":2}')
        for bad in (
            {"AcKd": 1, "KdAc": 1},
            {"8h8s": 1},
            {"AcAc": 1},
            {"3c3s": -1},
            {"AcAs": float("nan")},
            {"AcAs": 2},
            {"AcAs": 0},
            {"AcAs": 1e-80},
        ):
            spec = tiny()
            spec["ranges"][0] = bad
            with self.assertRaises(ValueError):
                Game(spec)
        for bad in ("33%,33%", "2x", "0%", "1.234%", "check"):
            spec = tiny()
            spec["streetMenus"]["river"][1]["bet"] = bad
            with self.assertRaises(ValueError):
                Game(spec)

    def test_seven_cards(self):
        fn = ctypes.CDLL(str(DLL)).strength
        fn.argtypes = [ctypes.c_uint64]
        fn.restype = ctypes.c_uint
        rng = random.Random(2065)
        samples = [rng.sample(DECK, 7) for _ in range(4000)]
        samples.extend(
            s.split()
            for s in [
                "Ac 2c 3c 4c 5c 7d 8h",
                "As 2d 3c 4h 5h 7d 8h",
                "2c 3c 4c 5c 6c 7d 8h",
                "Kh Ks Kc Ac As Ah 4s",
                "Ks Kh Qs Qh Js Jh 2c",
                "5s 5c 5d 5h 9h Tc 2c",
            ]
        )
        scores = {}
        for cards in samples:
            key = strength(cards)
            score = fn(sum(1 << DECK.index(c) for c in cards))
            self.assertEqual(score >> 26, key[0])
            self.assertEqual(scores.setdefault(key, score), score)
        ordered = [scores[k] for k in sorted(scores)]
        self.assertEqual(ordered, sorted(set(ordered)))


class Checkpoints(unittest.TestCase):
    def test_schedule_bounds(self):
        def schedule(**overrides):
            args = dict(rounds=512, dcfr=False, delay=0, checkpoints="", target_half_pct=None)
            args.update(overrides)
            return checkpoint_schedule(SimpleNamespace(**args))

        self.assertEqual(schedule(), [512])
        self.assertEqual(schedule(rounds=4096, delay=512, checkpoints="513,2048"), [513, 2048, 4096])
        self.assertEqual(schedule(rounds=4096, dcfr=True), [4096])
        for overrides, error in (
            (dict(rounds=513), "integer outside supported range"),
            (dict(rounds=4097, dcfr=True), "integer outside supported range"),
            (dict(delay=512), "bad delay"),
            (dict(delay=1, dcfr=True), "cannot delay DCFR"),
            (dict(delay=1, checkpoints="1"), "bad checkpoint schedule"),
            (dict(checkpoints="3,2"), "bad checkpoint schedule"),
            (dict(checkpoints="2,2"), "bad checkpoint schedule"),
            (dict(checkpoints="512"), "bad checkpoint schedule"),
            (dict(checkpoints=",".join(map(str, range(1, 65)))), "bad checkpoint schedule"),
            (dict(target_half_pct=float("nan")), "bad stopping target"),
        ):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, error):
                schedule(**overrides)

    def test_first_eligible_checkpoint_and_terminal_reason(self):
        schedule = [32, 64, 128]
        for target, final, count, reason in (
            (0.12, 0.0, 2, "gpu-checkpoint-target"),
            (0.01, 0.0, 3, "gpu-checkpoint-target"),
            (0.01, 0.02, 3, "iteration-limit"),
            (None, 0.0, 3, "iteration-limit"),
        ):
            with self.subTest(target=target, final=final):
                records = [
                    dict(rounds=n, half_pct=p)
                    for n, p in zip(schedule, [-0.1, 0.12, final])
                ]
                solver = Mock()
                solver.run.side_effect = records
                self.assertEqual(run_checkpoints(solver, schedule, target), (records[:count], reason))
                self.assertEqual([call.args[0] for call in solver.run.call_args_list], schedule[:count])


CMD = [sys.executable, "-B", str(HERE / "worker.py")]


@unittest.skipUnless(os.environ.get("RUN_CUDA") == "1", "requires an idle NVIDIA GPU")
class Hardware(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=DLL.parent)
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.spec = self.folder / "in.json"
        self.out = self.folder / "complete.rlp"
        self.cancel = self.folder / "cancel"
        self.spec.write_text(json.dumps(tiny()))
        self.cmd = [*CMD, "solve", self.spec, self.out, "--cancel", self.cancel]

    def invoke(self, cmd, success=False):
        run = subprocess.run(cmd, capture_output=True, timeout=60, check=False)
        reply = json.loads(run.stdout)
        self.assertEqual((run.returncode == 0, reply["ok"]), (success, success), reply)
        return reply

    def test_capacity(self):
        self.assertEqual(
            self.invoke([*self.cmd, "--cap", "1"])["code"], "gpu-out-of-memory"
        )
        self.assertFalse(self.out.exists())

    def test_delayed_average_and_stopping(self):
        spec = tiny()
        spec.update(
            ranges=[{"KdAc": 0.125}, {"AhJs": 0.7}],
            streetMenus=menus([[("", "")] * 2] * 3),
        )
        self.spec.write_text(json.dumps(spec))
        for bad in (["--delay", "-1"], ["--delay", "256"],
                    ["--delay", "32", "--checkpoints", "32"],
                    ["--checkpoints", "8,4"], ["--target-half-pct", "nan"]):
            self.invoke([*self.cmd, *bad])
        result = self.invoke([*self.cmd, "--delay", "7", "--checkpoints", "11,13",
                              "--rounds", "640", "--target-half-pct", "0.05"], True)
        self.assertEqual(result["gpu"]["rounds"], 11)
        self.assertEqual(result["stopReason"], "gpu-checkpoint-target")
        self.assertEqual(result["schedule"]["checkpoints"], [11, 13, 640])
        with self.out.open("rb") as fp:
            self.assertEqual(list(array("f", fp.read(8))), [10.0, 10.0])
        self.invoke([*CMD, "open", self.out, "--manifest", result["manifestSha256"]], True)

    def test_dcfr_root_and_response_against_enumeration(self):
        # Only OOP can open and only for the full stack. Compute the payoff
        # matrix independently from all 990 compatible unordered runouts.
        spec = tiny()
        spec.update(
            ranges=[{"KdAc": 1}, {"AhJs": 1}],
            streetMenus=menus([[("jam", ""), ("", "")], [("", "")]*2, [("", "")]*2]),
        )
        a, b = ["Kd", "Ac"], ["Ah", "Js"]
        deck = [c for c in DECK if c not in spec["board"] + a + b]
        score = 0
        for cards in combinations(deck, 2):
            board = spec["board"] + list(cards)
            ha, hb = strength(board + a), strength(board + b)
            score += (ha > hb) - (ha < hb)
        equity = score / 990
        regret = [[0., 0.], [0., 0.]]
        avg = [[0., 0.], [0., 0.]]
        def mix(side):
            pos = [max(r, 0.) for r in regret[side]]
            return [r/sum(pos) for r in pos] if sum(pos) else [.5, .5]
        for t in range(1, 13):
            for s in range(2):
                p, v = mix(s), mix(1-s)
                q = ([10*equity, 10*v[0] + 100*equity*v[1]] if not s
                     else [-10*v[1], -100*equity*v[1]])
                value = sum(x*y for x,y in zip(p, q))
                for j in range(2):
                    x = regret[s][j] + q[j] - value
                    regret[s][j] = x*(t**1.5/(t**1.5+1) if x >= 0 else .5)
                    avg[s][j] = avg[s][j]*((t-1)/t)**2 + p[j]
        self.spec.write_text(json.dumps(spec))
        self.invoke([*self.cmd, "--dcfr", "--delay", "3"])
        trace = self.folder / "samples.csv.gz"
        result = self.invoke([*self.cmd, "--dcfr", "--rounds", "12", "--trace", trace], True)
        from hashlib import sha256
        import gzip
        self.assertEqual(sha256(trace.read_bytes()).hexdigest(), result["traceSha256"])
        samples = gzip.decompress(trace.read_bytes()).splitlines()
        self.assertEqual(len(samples)-1,result["memory"]["samples"])
        tree = Tree(Game(spec))
        with self.out.open("rb") as fp:
            bank = array("f", fp.read(4*tree.units[0]))
        for s, i in enumerate((0, tree.trunk[0].edges[1][1])):
            offset = tree.trunk[i].offset
            for x, y in zip(bank[offset:offset+2], avg[s], strict=True):
                self.assertAlmostEqual(x, y, delta=1e-4)
        self.invoke([*CMD, "open", self.out, "--manifest", result["manifestSha256"]], True)

    def test_wider_ip_average_conserves_own_reach(self):
        spec = tiny()
        spec.update(
            pot=500, stack=2750,
            streetMenus=menus([[("50%", "3x"), ("33%,75%", "3x")],
                               [("75%", "3x")] * 2, [("100%", "3x")] * 2]),
        )
        spec["ranges"][1].update({"ThJh": 0.7, "KsJd": 1.0})
        self.spec.write_text(json.dumps(spec))
        self.invoke([*self.cmd, "--dcfr", "--rounds", "12"], True)
        tree = Tree(Game(spec))
        with self.out.open("rb") as fp:
            bank = array("f", fp.read(4 * tree.units[0]))
        total = sum((t / 12)**2 for t in range(1, 13))

        def visit(i, reach):
            n = tree.trunk[i]
            if n.kind != "d":
                return
            w = tree.widths[n.seat]
            rows = [bank[n.offset+k*w:n.offset+(k+1)*w] for k in range(len(n.edges))]
            for row, expected in zip(zip(*rows), reach[n.seat], strict=True):
                self.assertAlmostEqual(sum(row), expected, delta=1e-4)
            for (_, child), row in zip(n.edges, rows, strict=True):
                nxt = reach.copy()
                nxt[n.seat] = row
                visit(child, nxt)

        visit(0, [[total]*w for w in tree.widths])

    def test_full_width_counter_and_exact_checkdown(self):
        # No optional bets, stack too deep for automatic JAM. Every live
        # root accumulator must contain the exact triangular number.
        spec = tiny()
        spec.update(
            pot=1351,
            ranges=[{"KdAc": 0.125}, {"AhJs": 0.7}],
            streetMenus=menus([[("", "")] * 2] * 3),
        )
        self.spec.write_text(json.dumps(spec))
        self.invoke([*self.cmd, "--rounds", "513"])
        self.assertFalse(self.out.exists())
        result = self.invoke([*self.cmd, "--rounds", "512"], True)
        with self.out.open("rb") as fp:
            self.assertEqual(list(array("f", fp.read(8))), [131328.0, 131328.0])
        a, b = ["Kd", "Ac"], ["Ah", "Js"]
        deck = [c for c in DECK if c not in spec["board"] + a + b]
        total = 0
        for turn, river in combinations(deck, 2):
            board = spec["board"] + [turn, river]
            left, right = strength(board + a), strength(board + b)
            total += (left > right) - (left < right)
        self.assertAlmostEqual(
            result["gpu"]["bb_ev"], total * 13.51 / (2 * 990), places=5
        )
        # With no choice each seat's BR must equal its own policy EV.
        # Adding two independently rounded FP32 seat values loses precision.
        gpu = result["gpu"]
        self.assertEqual(gpu["bb_br"], gpu["bb_ev"])
        self.assertEqual(gpu["sb_br"], gpu["sb_ev"])
        self.assertAlmostEqual(gpu["sb_ev"], -total * 13.51 / (2 * 990), places=5)

    def test_publish_and_tamper(self):
        result = self.invoke([*self.cmd, "--rounds", "2"], True)
        self.assertEqual(result["quality"], "not-evaluated")
        self.assertTrue(result["contextVerified"])
        self.invoke(self.cmd)
        self.invoke(
            [*CMD, "open", self.out, "--manifest", result["manifestSha256"]], True
        )
        self.invoke([*CMD, "open", self.out, "--manifest", "a" * 64])
        with self.out.open("r+b") as fp:
            first = fp.read(1)
            fp.seek(0)
            fp.write(bytes([first[0] ^ 1]))
        self.invoke([*CMD, "open", self.out])
        with self.out.open("r+b") as fp:
            fp.truncate(self.out.stat().st_size - 1)
        self.invoke([*CMD, "open", self.out])

    def test_failed_disk_audit(self):
        # Exercise the real commit path after all banks were flushed and
        # CUDA was released, without adding a fault switch to the worker.
        script = """
import sys
sys.path.insert(0,sys.argv.pop(1))
import worker
def fail(*args):
    raise ValueError("injected audit failure")
worker.audit.verify=fail
sys.exit(worker.main())
"""
        result = self.invoke(
            [
                sys.executable,
                "-B",
                "-c",
                script,
                str(HERE),
                *self.cmd[3:],
                "--rounds",
                "1",
            ]
        )
        self.assertEqual(result["message"], "injected audit failure")
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.folder.glob("*.partial")))

    def test_cancel_and_interrupt(self):
        for kill in (False, True):
            with subprocess.Popen(
                [*self.cmd, "--rounds", "4"], stdout=subprocess.PIPE
            ) as child:
                try:
                    limit = time.monotonic() + 45
                    while not list(self.folder.glob("*.partial")):
                        self.assertIsNone(child.poll())
                        self.assertLess(time.monotonic(), limit)
                        time.sleep(0.002)
                    if kill:
                        child.kill()
                    else:
                        self.cancel.touch()
                    stdout, _ = child.communicate(timeout=20)
                    self.assertNotEqual(child.returncode, 0)
                    if not kill:
                        self.assertEqual(json.loads(stdout)["code"], "cancelled")
                        self.cancel.unlink()
                        self.assertFalse(list(self.folder.glob("*.partial")))
                finally:
                    if child.poll() is None:
                        child.kill()
            self.assertFalse(self.out.exists())
            self.invoke([*CMD, "open", self.out])
        for leftover in self.folder.glob("*.partial"):
            self.invoke([*CMD, "open", leftover])


if __name__ == "__main__":
    unittest.main(verbosity=2)
