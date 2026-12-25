"""Failure injection and capacity tests using tiny public fixtures, no training."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from unittest import TestCase
from unittest.mock import patch
from os import fstat
from weakref import ref

from . import archive, candidate, compact
from .capacity import Sink
from .test_evaluate import spot
from .test_stream_eval import fixture
from .test_compact import FRAME

class SaveRobustness(TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.src = self.folder / "input.rlp"
        self.pin = fixture(self.src, spot("jam"))

    def failed_save(self, fault):
        target = self.folder / "failed.rls"
        entered = [Event(), Event()]
        stopped = Event()
        # Both encoders start before one fails. Unmodified executor behavior
        # spends this whole timeout waiting for the unrelated task.
        def encode(layout, group, replay, mode, values, strategy, actions, errors, sink, timings=None, activity=None):
            if group not in (1, 2):
                raise AssertionError("unexpected third queued bank")
            entered[group-1].set()
            if not entered[2-group].wait(2):
                raise AssertionError("second encoder was not admitted")
            if fault in ("first", "later") and group == (1 if fault == "first" else 2):
                raise OSError("sentinel encoder failure")
            if fault == "write" and group == 1:
                yield b"unused writer-failure packet"
                return
            end = monotonic() + 3
            while monotonic() < end:
                try:
                    sink.check()
                except InterruptedError:
                    stopped.set()
                    raise
                sleep(.005)
            raise AssertionError("unrelated encoder was left running")
        start = monotonic()
        spans = {}
        with archive.source(self.src, self.pin) as inputs:
            with patch("study.archive._encode", encode):
                if fault == "write":
                    with patch.object(Sink, "write_block", side_effect=OSError("sentinel disk failure")):
                        with self.assertRaisesRegex(OSError, "sentinel disk failure"):
                            archive.save_banks(target, *inputs, mode="standard", audit=False, workers=2, timings=spans)
                else:
                    with self.assertRaisesRegex(OSError, "sentinel encoder failure"):
                        archive.save_banks(target, *inputs, mode="standard", audit=False, workers=2, timings=spans)
        self.assertTrue(stopped.is_set(), "sibling did not observe internal abort")
        self.assertEqual(spans["failed_task_count"], 0 if fault == "write" else 1)
        self.assertLess(monotonic()-start, 2.5)
        self.assertFalse(target.exists())
        self.assertFalse(list(self.folder.glob("*.partial")))
        self.assertFalse((self.folder / ".study-save.lock").exists())

    def test_first_worker_failure_aborts_later_worker(self):
        self.failed_save("first")

    def test_later_worker_failure_cannot_be_masked_by_earlier_cancellation(self):
        self.failed_save("later")

    def test_writer_failure_aborts_live_worker(self):
        self.failed_save("write")

    def test_handle_identity_detects_in_place_mutation(self):
        path = self.folder / "private.f32"
        path.write_bytes(b"123456789")
        with path.open("rb") as handle:
            initial = fstat(handle.fileno())
            compact._unchanged(path, initial, handle)
            other = self.folder / "different.f32"
            other.write_bytes(path.read_bytes())
            with other.open("rb") as other_handle:
                with self.assertRaisesRegex(ValueError, "policy changed"):
                    compact._unchanged(path, initial, other_handle)
            with path.open("ab") as output:
                output.write(b"0")
            with self.assertRaisesRegex(ValueError, "policy changed"):
                compact._unchanged(path, initial, handle)

    def test_evaluate_releases_physical_raw_before_encoder_yield(self):
        from . import rlp
        from .stream_eval import evaluate, _read
        captured = []
        reader = rlp._reader(None)
        def record(handle, count):
            raw = _read(handle, count)
            captured.append(ref(raw))
            return raw
        with reader.open_session_archive(self.src) as fp:
            game, tree, _ = reader.metadata(fp, self.pin)
            banks = evaluate(fp, game, tree, read=record)
            group, values, policy, action = next(banks)
            self.assertEqual(group, 1)
            self.assertEqual(len(captured), 2)
            self.assertIsNotNone(captured[0]())  # root still needed for final evaluation
            self.assertIsNone(captured[1]())     # no alias / held raw bank during encode
            self.assertEqual(policy.size, tree.units[1])
            banks.close()

    def test_serial_and_parallel_budget_geometry_and_exact_recheck(self):
        _, tree = compact.geometry(FRAME)
        native = dict(banks=1, workspace=100, replay=100, budget=10**10, bound="ram")
        q = candidate.capacity(tree, native, 10**10, None, "standard", audit=False, threads=1)
        b = q["sharedSaveBuffers"]
        self.assertEqual(b["sourceRawBankBytes"], 4*tree.units[1])
        self.assertGreaterEqual(b["layoutSlotBytes"], 4*sum(tree.units))
        self.assertGreater(b["codecScratchBytes"], 0)
        self.assertGreater(b["retainedPolicyCodeBytes"], 4*tree.units[1])
        self.assertEqual(b["serial"], max(b["group"], b["root"]))
        self.assertGreaterEqual(q["serialSaveBytes"], b["serial"])
        required = max(q["saveBytes"], q["auditBytes"], q["reopenBytes"])
        candidate.recheck(q, required, 10**10, "save")
        with self.assertRaisesRegex(candidate.Failure, "memory"):
            candidate.recheck(q, required-1, 10**10, "save")
        # A later readback reservation is distinct from the writer admission.
        forced = dict(q, reopenBytes=required+1)
        with self.assertRaisesRegex(candidate.Failure, "memory"):
            candidate.recheck(forced, required, 10**10, "save")
