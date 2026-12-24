"""Host-only worker lifecycle tests. No CUDA driver, new solve, or private data."""
from array import array
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"cuda"/"worker"))
import worker
import monitor
import export_fast
import audit
import reader
from study import direct_full
from test_resident_layout import fixture


class Clock:
    t = 0.
    def __call__(self):
        return self.t


class Lifecycle(unittest.TestCase):
    @contextmanager
    def run_case(self, save):
        with TemporaryDirectory() as folder, ExitStack() as mocks:
            path = Path(folder)
            spec = fixture()
            spec["streetMenus"]["flop"][0]["bet"] = "50%,75%"
            source = path/"game.json"
            source.write_text(json.dumps(spec))
            args = SimpleNamespace(cmd="solve", input=source, out=path/"test.rls", cap=worker.LIMIT,
                                   cancel=None, timeout=10, save_timeout=10, recovery_timeout=10,
                                   dcfr=True, auto_layout=False, auto_layout_v2=False, turn_iso=False,
                                   frontier_batches=False, fast_export=True, hand_iso=False, river_iso=False,
                                   g6=False, fused_reach=False, e6m9=True, direct_full=True,
                                   full_limit_mib=None, full_workers=2, rounds=8, trace=None, delay=0,
                                   checkpoints="", target_half_pct=.5, audit=False)
            clock = Clock()
            watcher = Mock()
            watcher.rows = [(worker.LIMIT*2, 0, 40)]
            watcher.stats = [(100, 0, 100)]
            watcher.owned = 100
            watcher.result.return_value = dict(resident_samples=1)
            watcher.phase.return_value = dict(owned=100)
            def watch(poll):
                watcher.check.side_effect = poll
                watcher.await_sample.side_effect = poll
                watcher.close.side_effect = poll
                return watcher
            gpu = Mock(free_at_start=worker.LIMIT*2, bytes=dict(owned=100, diagnostic_readback=0))
            engine = Mock(monitor=watcher)
            solver = Mock(e=engine)
            def train(until):
                clock.t = 9.
                return dict(rounds=until, half_pct=.49, owned=100,
                            nodes=worker.Tree(worker.Game(spec)).nodes,
                            state_bytes=solver.state)
            solver.run.side_effect = train

            def make_solver(e, tree, weights):
                solver.state = tree.state
                return solver
            def fake_policy(fp, game, tree, train, ranks, solver, poll, rounds):
                # An authentic small frozen all-zero average means uniform play.
                from hashlib import sha256
                hashes = []
                for n in audit.bank_sizes(tree):
                    poll()
                    data = array("f", [0.])*n
                    fp.write(data)
                    hashes.append(sha256(data).hexdigest())
                return hashes

            def write(*params):
                poll = params[-1]
                return save(clock, poll, args)

            mocks.enter_context(patch.object(worker, "now", clock))
            mocks.enter_context(patch.object(worker, "sleep"))
            mocks.enter_context(patch.object(worker, "device", return_value={}))
            mocks.enter_context(patch.object(worker, "build_hash", return_value="a"*64))
            mocks.enter_context(patch.object(audit, "Ranks"))
            mocks.enter_context(patch.object(monitor, "Watch", side_effect=watch))
            mocks.enter_context(patch.object(monitor, "memory", return_value=dict(commit=1<<40, available=1<<40)))
            mocks.enter_context(patch.dict(sys.modules, dict(driver=SimpleNamespace(BudgetedDriver=lambda: gpu),
                                  training=SimpleNamespace(Engine=lambda *a, **kw: engine, Solver=make_solver))))
            mocks.enter_context(patch.object(direct_full, "plan", return_value=[None, None, "b"*64]))
            mocks.enter_context(patch.object(direct_full, "write", side_effect=write))
            mocks.enter_context(patch.object(export_fast, "write", side_effect=fake_policy))
            # Native accumulator validation is independent of the lifecycle.
            def verify(fp, tree, ranks, hashes, rounds, poll):
                from hashlib import sha256
                for n, h in zip(audit.bank_sizes(tree), hashes, strict=True):
                    poll()
                    self.assertEqual(sha256(fp.read(4*n)).hexdigest(), h)
            mocks.enter_context(patch.object(export_fast, "verify", side_effect=verify))
            # This is a mock driver test on CI Linux too.
            mocks.enter_context(patch.object(worker.sys, "platform", "win32"))
            yield args, clock, solver

    def test_save_owns_independent_clock(self):
        def save(clock, poll, args):
            clock.t += 2
            poll()
            return dict(manifestSha256="c"*64, archiveVerified=True, quality={"halfPct":.49},
                        qualityTargetMet=True)
        with self.run_case(save) as (args, _, solver), ExitStack() as cleanup:
            result = worker.execute(args, cleanup)
            self.assertTrue(result["qualityTargetMet"])
            self.assertEqual(solver.run.call_count, 1)

    def test_failed_save_retains_authenticated_frozen_policy(self):
        def save(clock, poll, args):
            clock.t += 11
            poll()
        with self.run_case(save) as (args, _, solver), ExitStack() as cleanup:
            result = worker.execute(args, cleanup)
            self.assertFalse(result["ok"])
            self.assertEqual((result["phase"], result["code"]), ("save", "save-timeout"))
            receipt = result["recovery"]
            self.assertEqual(receipt["kind"], "frozen-policy")
            recovery = Path(receipt["archivePath"])
            self.assertEqual(recovery.parent, args.out.parent)
            self.assertFalse(args.out.exists())
            with recovery.open("rb") as fp:
                _, _, info = reader.metadata(fp, receipt["manifestSha256"])
            self.assertTrue(info["archiveVerified"])
            self.assertEqual(info["gpu"]["rounds"], 8)
            self.assertEqual(solver.run.call_count, 1)

    def test_cancel_does_not_continue_into_fallback(self):
        def save(clock, poll, args):
            raise worker.Cancelled("cancel requested")
        with self.run_case(save) as (args, _, _), ExitStack() as cleanup:
            with self.assertRaises(worker.Cancelled):
                worker.execute(args, cleanup)
            self.assertFalse(list(args.out.parent.glob("*.rlp")))


class PhysicalCandidate(unittest.TestCase):
    def test_verified_candidate_on_near_target_crossing(self):
        from hashlib import sha256
        from study.stream_eval import _library
        from study.store import open_study
        spec = fixture()
        game = worker.Game(spec)
        tree = worker.Tree(game)
        train = worker.resident_layout.prepare(game, tree, False, True)
        from ctypes import c_void_p, c_int
        ranks = SimpleNamespace(lib=_library())
        ranks.lib.valid_bank.argtypes = [c_void_p, c_int, c_int]
        solver = SimpleNamespace(avg=[None]*50, e=SimpleNamespace(
            monitor=SimpleNamespace(check=lambda: None),
            pull=lambda pointer, size: array("f", [0.])*size))
        summary = dict(inputSha256=sha256(json.dumps(spec).encode()).hexdigest(),
                       algorithm=worker.e6m9.ALGORITHM, buildSha256="a"*64)
        # First obtain the actual quality of the fixed uniform policy. Use
        # the native evaluator and actual physical writer, not a fake value.
        from study.parallel_full import _quality
        quality = {}
        def measured(*args):
            data, q = _quality(*args)
            quality.update(q)
            record.update(dict(zip(("bb_ev", "sb_ev", "bb_br", "sb_br"), q["evBb"]+q["brBb"])))
            return data, q
        record = dict(rounds=8)
        with TemporaryDirectory() as folder, patch.object(monitor, "memory", return_value={
                "commit": 1 << 40}), patch.object(direct_full, "_quality", side_effect=measured):
            args = SimpleNamespace(out=Path(folder)/"baseline.rls", target_half_pct=None,
                                   full_workers=2, audit=True)
            plan = direct_full.plan(args.out, tree, None)
            with ExitStack() as publish:
                baseline = direct_full.write(publish, args, plan, game, tree, train, ranks,
                                             solver, summary, record, lambda: None)
            self.assertGreater(quality["halfPct"], 0)
            args.out = Path(folder)/"candidate.rls"
            args.target_half_pct = quality["halfPct"]-1e-8
            record["half_pct"] = quality["halfPct"]-2e-8
            with ExitStack() as publish:
                result = direct_full.write(publish, args, plan, game, tree, train, ranks,
                                           solver, summary, record, lambda: None)
            self.assertFalse(result["qualityTargetMet"])
            self.assertEqual(result["quality"], baseline["quality"])
            with open_study(args.out, result["manifestSha256"]) as study:
                self.assertTrue(study.verify())
                self.assertFalse(study.meta["provenance"]["qualityTargetMet"])


if __name__ == "__main__":
    unittest.main()


