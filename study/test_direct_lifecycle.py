"""Host-only worker lifecycle tests. No CUDA driver, new solve, or private data."""
from array import array
from contextlib import ExitStack, contextmanager
import json
import os
import subprocess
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

real_direct_write = direct_full.write
real_direct_plan = direct_full.plan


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
                if watcher.close.side_effect is None:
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
                return save(clock, poll, params[1], params[0])

            mocks.enter_context(patch.object(worker, "now", clock))
            mocks.enter_context(patch.object(worker, "sleep"))
            mocks.enter_context(patch.object(worker, "device", return_value={}))
            mocks.enter_context(patch.object(worker, "build_hash", return_value="a"*64))
            mocks.enter_context(patch.object(audit, "Ranks"))
            mocks.enter_context(patch.object(monitor, "Watch", side_effect=watch))
            mocks.enter_context(patch.object(monitor, "memory", return_value=dict(commit=1<<40, available=1<<40)))
            mocks.enter_context(patch.dict(sys.modules, dict(driver=SimpleNamespace(BudgetedDriver=lambda: gpu),
                                  training=SimpleNamespace(Engine=lambda *a, **kw: engine, Solver=make_solver))))
            mocks.enter_context(patch.object(direct_full, "plan", return_value=[SimpleNamespace(study_bytes=None), None, "b"*64]))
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
        def save(clock, poll, args, publication):
            clock.t += 2
            poll()
            @contextmanager
            def commit():
                yield
                args.out.write_bytes(b"candidate")
            publication.enter_context(commit())
            return dict(manifestSha256="c"*64, archiveVerified=True, quality={"halfPct":.49},
                        qualityTargetMet=True)
        with self.run_case(save) as (args, _, solver), ExitStack() as cleanup:
            result = worker.execute(args, cleanup)
            self.assertTrue(result["qualityTargetMet"])
            self.assertEqual(args.out.read_bytes(), b"candidate")
            self.assertFalse(list(args.out.parent.glob("*.candidate.rls")))
            self.assertEqual(solver.run.call_count, 1)

    def test_failed_save_retains_authenticated_frozen_policy(self):
        def save(clock, poll, args, publication):
            clock.t += 11
            poll()
        with self.run_case(save) as (args, _, solver), ExitStack() as cleanup:
            from contextlib import redirect_stderr
            from io import StringIO
            phases = StringIO()
            args.phase_progress = True
            with redirect_stderr(phases):
                result = worker.execute(args, cleanup)
            self.assertIn("rl-progress recover 8", phases.getvalue().splitlines())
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

    def test_recovery_disk_rejection_preserves_primary_error(self):
        from study.capacity import Budget
        def save(clock, poll, args, publication):
            raise OSError("disk fault")
        with self.run_case(save) as (args, _, _), ExitStack() as cleanup, \
                patch.object(Budget, "plan", return_value={"reasons": ["insufficient free disk"]}):
            result = worker.execute(args, cleanup)
            self.assertEqual((result["code"], result["phase"]), ("save-io", "save"))
            self.assertEqual(result["recoveryError"]["phase"], "recovery")
            self.assertNotIn("recovery", result)
        self.assertFalse(args.out.exists())

    def test_recovery_does_not_overwrite_existing_policy(self):
        def save(clock, poll, args, publication):
            raise ValueError("bad Full")
        with self.run_case(save) as (args, _, _), ExitStack() as cleanup:
            prior = args.out.with_suffix(".recovery.rlp")
            prior.write_bytes(b"existing policy")
            result = worker.execute(args, cleanup)
            self.assertEqual(result["code"], "save-rejected")
            self.assertNotIn("recovery", result)
            self.assertIn("already exists", result["recoveryError"]["message"])
            self.assertEqual(prior.read_bytes(), b"existing policy")

    def test_recovery_itself_has_a_deadline(self):
        def save(clock, poll, args, publication):
            clock.t += 11
            poll()
        with self.run_case(save) as (args, clock, _), ExitStack() as cleanup:
            def recover(*params):
                clock.t += 10
                params[-2]()
            with patch.object(export_fast, "write", side_effect=recover):
                result = worker.execute(args, cleanup)
                self.assertEqual(result["code"], "save-timeout")
                self.assertEqual(result["recoveryError"]["code"], "recovery-timeout")
                self.assertNotIn("recovery", result)
            self.assertFalse(args.out.exists())

    def test_cancel_does_not_continue_into_fallback(self):
        def save(clock, poll, args, publication):
            raise worker.Cancelled("cancel requested")
        with self.run_case(save) as (args, _, _), ExitStack() as cleanup:
            result = worker.execute(args, cleanup)
            self.assertEqual((result["code"], result["phase"]), ("cancelled", "save"))
            self.assertFalse(list(args.out.parent.glob("*.rlp")))

    def write_real_candidate(self, clock, poll, args, publication):
        # Real encoder, real Full and digest, simulated already frozen GPU
        # buffers. Every zero accumulator corresponds to uniform play.
        from ctypes import c_void_p, c_int
        from hashlib import sha256
        from study.parallel_full import _quality
        from study.stream_eval import _library
        spec = json.loads(args.input.read_text())
        game = worker.Game(spec)
        tree = worker.Tree(game)
        train = worker.resident_layout.prepare(game, tree, False, True)
        ranks = SimpleNamespace(lib=_library())
        ranks.lib.valid_bank.argtypes = [c_void_p, c_int, c_int]
        solver = SimpleNamespace(avg=[None]*50, e=SimpleNamespace(
            monitor=SimpleNamespace(check=poll),
            pull=lambda pointer, size: array("f", [0.])*size))
        record = dict(rounds=8)
        def measured(*items):
            data, q = _quality(*items)
            record.update(dict(zip(("bb_ev", "sb_ev", "bb_br", "sb_br"), q["evBb"]+q["brBb"])))
            return data, q
        summary = dict(inputSha256=sha256(args.input.read_bytes()).hexdigest(),
                       algorithm=worker.e6m9.ALGORITHM, buildSha256="a"*64)
        with patch.object(direct_full, "_quality", side_effect=measured):
            return real_direct_write(publication, args, real_direct_plan(args.out, tree, None),
                                     game, tree, train, ranks, solver, summary, record, poll)

    def check_retained(self, result, args):
        from study.store import open_study
        self.assertFalse(result["ok"])
        self.assertFalse(args.out.exists())
        receipt = result["recovery"]
        self.assertEqual(receipt["kind"], "verified-full")
        candidate = Path(receipt["archivePath"])
        self.assertEqual(candidate.parent, args.out.parent)
        self.assertTrue(candidate.name.endswith(".candidate.rls"))
        self.assertTrue(receipt["archiveByteVerified"])
        self.assertFalse(receipt["archiveSemanticVerified"])
        with open_study(candidate, receipt["manifestSha256"]) as db:
            self.assertTrue(db.verify())
            self.assertEqual(db.meta["provenance"]["quality"], receipt["quality"])
        self.assertEqual(len(list(args.out.parent.glob("*.rls"))), 1)

    def test_late_trace_failure_retains_single_verified_full(self):
        with self.run_case(self.write_real_candidate) as (args, _, _), ExitStack() as cleanup:
            args.trace = args.out.parent/"missing"/"trace.gz"
            result = worker.execute(args, cleanup)
            self.assertEqual(result["code"], "save-io")
            self.check_retained(result, args)

    def test_late_promotion_failure_retains_single_verified_full(self):
        with self.run_case(self.write_real_candidate) as (args, _, _), ExitStack() as cleanup:
            def only_final(call):
                def operation(src, dst, *a, **kw):
                    if Path(dst) == args.out:
                        raise OSError("final promotion denied")
                    return call(src, dst, *a, **kw)
                return operation
            with patch.object(os, "rename", side_effect=only_final(os.rename)), \
                 patch.object(os, "link", side_effect=only_final(os.link)):
                result = worker.execute(args, cleanup)
            self.assertEqual(result["code"], "save-io")
            self.check_retained(result, args)

    def test_teardown_failure_quarantines_candidate(self):
        with self.run_case(self.write_real_candidate) as (args, _, solver), ExitStack() as cleanup:
            solver.e.monitor.close.side_effect = RuntimeError("device shutdown")
            result = worker.execute(args, cleanup)
            self.assertEqual(result["code"], "save-rejected")
            self.assertFalse(args.out.exists())
            receipt = result["recovery"]
            self.assertEqual(receipt["kind"], "quarantined-full")
            self.assertFalse(receipt["contextVerified"])
            self.assertFalse(receipt["archiveByteVerified"])
            self.assertTrue(Path(receipt["archivePath"]).exists())

    def test_direct_writer_enforces_shared_block_limit_before_publication(self):
        from study import capacity
        with self.run_case(self.write_real_candidate) as (args, _, _), ExitStack() as cleanup, \
                patch.object(capacity, "MAX_PHYSICAL_BLOCK_BYTES", 8):
            result = worker.execute(args, cleanup)
            self.assertFalse(result["ok"])
            self.assertEqual(result["code"], "save-rejected")
            self.assertIn("physical block exceeds size contract", result["message"])
            self.assertFalse(args.out.exists())
            self.assertEqual(result["recovery"]["kind"], "frozen-policy")

    def test_damaged_candidate_cannot_be_registered(self):
        def corrupt(path, output):
            with path.open("r+b") as fp:
                fp.seek(9)
                data = fp.read(1)
                fp.seek(9)
                fp.write(bytes((data[0] ^ 1,)))
            raise OSError("rename failed")
        with self.run_case(self.write_real_candidate) as (args, _, _), ExitStack() as cleanup, \
                patch.object(worker, "promote_full", side_effect=corrupt, create=True):
            result = worker.execute(args, cleanup)
            self.assertFalse(args.out.exists())
            self.assertEqual(result["recovery"]["kind"], "quarantined-full")
            self.assertFalse(result["recovery"]["archiveByteVerified"])
            self.assertIn("recoveryError", result)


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
            phases = []
            args.export_progress = phases.append
            plan = direct_full.plan(args.out, tree, None)
            with ExitStack() as publish:
                baseline = direct_full.write(publish, args, plan, game, tree, train, ranks,
                                             solver, summary, record, lambda: None)
            self.assertGreater(quality["halfPct"], 0)
            args.out = Path(folder)/"candidate.rls"
            args.audit = False
            args.target_half_pct = quality["halfPct"]-1e-8
            record["half_pct"] = quality["halfPct"]-2e-8
            with ExitStack() as publish:
                result = direct_full.write(publish, args, plan, game, tree, train, ranks,
                                           solver, summary, record, lambda: None)
            self.assertFalse(result["qualityTargetMet"])
            self.assertTrue(result["archiveVerified"])
            self.assertEqual(result["quality"], baseline["quality"])
            self.assertEqual(phases, ["audit", "audit"])
            with open_study(args.out, result["manifestSha256"]) as study:
                self.assertTrue(study.verify())
                self.assertFalse(study.meta["provenance"]["qualityTargetMet"])


@unittest.skipUnless(os.environ.get("RUN_CUDA") == "1", "requires idle Windows CUDA GPU and built worker")
class HardwareLifecycle(unittest.TestCase):
    def test_tiny_multiscale_failure_and_late_recovery(self):
        from hashlib import sha256
        from study import codec, parallel_full
        from study.store import open_study
        root = Path(__file__).resolve().parents[1]
        worker_file = root/"cuda"/"worker"/"worker.py"
        spec = fixture()
        spec["streetMenus"]["flop"][0]["bet"] = "50%,75%"
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            source = folder/"input.json"
            source.write_text(json.dumps(spec))
            command = [sys.executable, "-B", str(worker_file), "solve", str(source)]
            flags = ["--rounds", "8", "--dcfr", "--auto-layout-v2", "--direct-full",
                     "--full-workers", "2", "--timeout", "60", "--save-timeout", "60",
                     "--recovery-timeout", "60"]
            def invoke(cmd, expected):
                reply = subprocess.run(cmd, cwd=root, capture_output=True, timeout=190)
                row = json.loads(reply.stdout)
                self.assertEqual((reply.returncode == 0, row["ok"]), (expected, expected), row)
                return row
            normal_path = folder/"normal.rls"
            normal = invoke(command + [str(normal_path), *flags, "--audit"], True)
            fail = folder/"fail.rls"
            # The cap is test-only; the real native encoder, writer, training
            # and policy recovery all run unchanged.
            inject = ("import sys; sys.path.insert(0,'cuda/worker'); "
                      "from study import capacity; import worker; "
                      "capacity.MAX_PHYSICAL_BLOCK_BYTES=8; sys.argv=sys.argv[1:]; "
                      "raise SystemExit(worker.main())")
            failed = invoke([sys.executable, "-B", "-c", inject, str(worker_file),
                             "solve", str(source), str(fail), *flags], False)
            self.assertEqual(failed["recovery"]["kind"], "frozen-policy")
            self.assertFalse(fail.exists())
            receipt = failed["recovery"]
            opened = invoke([sys.executable, "-B", str(worker_file), "open",
                             receipt["archivePath"], "--manifest", receipt["manifestSha256"]], True)
            self.assertEqual(opened["quality"], "not-evaluated")
            recovered = folder/"reconstructed.rls"
            rebuilt = parallel_full.save(receipt["archivePath"], receipt["manifestSha256"], recovered,
                                         workers=2)
            with open_study(normal_path, normal["manifestSha256"]) as a, \
                 open_study(recovered, rebuilt["manifestSha256"]) as b:
                self.assertTrue(a.verify_semantic())
                self.assertTrue(b.verify_semantic())
                self.assertEqual(len(a._blocks.index), 2402)
                for key in a._blocks.index:
                    self.assertEqual(codec.unpack(a._blocks._raw(key), 8<<20),
                                     codec.unpack(b._blocks._raw(key), 8<<20), key)
            late_path = folder/"late.rls"
            late = invoke(command + [str(late_path), *flags, "--trace",
                          str(folder/"missing"/"trace.gz")], False)
            candidate = late["recovery"]
            self.assertEqual(candidate["kind"], "verified-full")
            self.assertFalse(late_path.exists())
            self.assertEqual(candidate["manifestSha256"], normal["manifestSha256"])
            self.assertEqual(sha256(Path(candidate["archivePath"]).read_bytes()).digest(),
                             sha256(normal_path.read_bytes()).digest())


if __name__ == "__main__":
    unittest.main()


