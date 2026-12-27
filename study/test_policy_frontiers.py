"""An actual saved policy with low support, zeros and asymmetric blockers."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase, mock

import numpy as np

from . import policy_archive as archive, policy_views as v
from .test_policy_archive_pipeline import public_spool


class PhysicalTurns(TestCase):
    def setUp(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        frame = public_spool(folder/"spool", (8, 13))
        output = folder/"study.rls"
        pin = archive.save_policy(frame, folder/"spool", output, {})["manifestSha256"]
        self.db = self.enterContext(archive.open_policy(output, pin))
        self.root = self.db._position(())
        self.enterContext(mock.patch.object(v.os, "cpu_count", return_value=12))
        self.enterContext(mock.patch.object(v.os, "process_cpu_count", return_value=12, create=True))
        self.enterContext(mock.patch.object(v, "_host_room", return_value=2**32))
        self.enterContext(mock.patch.object(v, "_MIN_PHYSICAL_CELLS", 0))

    def run_root(self, *, frontiers=None, limit=None, cancel=None, progress=None):
        prefix = frontiers if frontiers is not None else v.FlopFrontiers(self.db)
        values, actions, peak, route = v._flop(self.db, self.root, cancel, limit, prefix, progress, True)
        self.assertEqual((prefix.bank_runs, prefix.completed), (49, 49))
        return prefix.sums.tobytes(), values.tobytes(), actions.tobytes(), route, peak

    def serial(self):
        with mock.patch.object(v, "_MIN_PHYSICAL_CELLS", 2**60):
            return self.run_root()

    def test_same_bytes_for_whole_and_partitioned_early_showdowns(self):
        tree = self.db._tree
        cells = len(tree.group)*sum(tree.widths)+tree.units[1]
        for limit, route in ((cells, "bulk-bank"), (cells-1, "partitioned-bank")):
            with self.subTest(limit=limit), mock.patch.object(v, "MAX_VISIT_CELLS", limit):
                reference = self.serial()
                self.assertEqual(reference[3], route)
                with mock.patch.object(v, "_partitioned_bank", side_effect=AssertionError("serial")):
                    result = self.run_root()
                self.assertEqual(result[:4], reference[:4])
                self.assertGreater(result[4], reference[4])

    def test_out_of_order_finish_cancellation_and_exact_resume(self):
        reference = self.serial()
        run = v._PhysicalTurns.run
        second = Event()
        prefix = v.FlopFrontiers(self.db)
        events = []

        def reordered(plan, group, budget, cancel):
            if group == 1:
                self.assertTrue(second.wait(5))
            result = run(plan, group, budget, cancel)
            if group == 2:
                second.set()
            return result

        with mock.patch.object(v._PhysicalTurns, "run", reordered), self.assertRaises(InterruptedError):
            self.run_root(frontiers=prefix, cancel=lambda: bool(events),
                          progress=lambda i, count: events.append(i))
        self.assertEqual(events, [1])
        self.assertEqual((prefix.completed, prefix.bank_runs), (1, 1))
        result = self.run_root(frontiers=prefix, progress=lambda i, count: events.append(i))
        self.assertEqual(events, list(range(1, 50)))
        self.assertEqual(result[:4], reference[:4])

    def test_scratch_admission_and_runtime_pressure_return_to_serial(self):
        reference = self.serial()
        with mock.patch.object(v._PhysicalTurns, "run", side_effect=AssertionError("budget")):
            self.assertEqual(self.run_root(limit=reference[4])[:4], reference[:4])
        run = v._PhysicalTurns.run
        seen = Event()

        def pressure(plan, group, budget, cancel):
            if group == 2:
                seen.set()
                raise v.ResourceBudgetExceeded("test", "VALUE_LIMIT_HOST")
            return run(plan, group, budget, cancel)

        with mock.patch.object(v._PhysicalTurns, "run", pressure):
            result = self.run_root()
        self.assertTrue(seen.is_set())
        self.assertEqual(result[:4], reference[:4])

    def test_selected_turns_under_pressure_resume_from_selected_depth(self):
        db = self.db
        paths = v._partition_turns(db)
        prefix, events = v.FlopFrontiers(db), []
        run = v._PhysicalTurns.run
        stopped = Event()

        def pressure(plan, group, budget, cancel):
            if group == 8:
                stopped.set()
                raise v.ResourceBudgetExceeded("test", "VALUE_LIMIT_HOST")
            return run(plan, group, budget, cancel)

        pos = db._position(paths[-1])
        with mock.patch.object(v._PhysicalTurns, "run", pressure):
            values, actions, *_ = v._flop(db, pos, None, None, prefix, lambda i, n: events.append(i),
                                          True, paths[-1])
        self.assertTrue(stopped.is_set())
        self.assertEqual(events, list(range(50)))
        self.assertEqual(prefix.completed, 0)
        self.assertEqual(prefix.through[-1], 49)
        with mock.patch.object(v, "_MIN_PHYSICAL_CELLS", 2**60):
            ref = v._flop(db, pos, None, None, v.FlopFrontiers(db), None, True, paths[-1])
        self.assertEqual((values.tobytes(), actions.tobytes()), (ref[0].tobytes(), ref[1].tobytes()))
        self.assertEqual(self.run_root(frontiers=prefix)[:3], self.serial()[:3])

    def test_corrupt_blocks_and_incomplete_banks_never_commit(self):
        prefix = v.FlopFrontiers(self.db)
        blocks = self.db._blocks
        get = blocks._raw_chunk

        def corrupt(i):
            data, size, pin = get(i)
            return bytes([data[0] ^ 1])+data[1:], size, pin

        with mock.patch.object(blocks, "_raw_chunk", side_effect=corrupt):
            with self.assertRaisesRegex(ValueError, "corrupt policy chunk"):
                self.run_root(frontiers=prefix)
        self.assertEqual(prefix.completed, 0)
        saved = blocks.bank_counts[0]
        try:
            blocks.bank_counts[0] = saved[0]+1, saved[1], saved[2]
            with self.assertRaisesRegex(ValueError, "incomplete physical frontier"):
                self.run_root(frontiers=prefix)
        finally:
            blocks.bank_counts[0] = saved
        self.assertIsNone(prefix.sums)

    def test_no_cross_archive_or_nonfinite_frontier(self):
        prefix = v.FlopFrontiers(self.db)
        with mock.patch.object(v._PhysicalTurns, "run", return_value=np.asarray([np.nan])):
            with self.assertRaisesRegex(ValueError, "invalid policy frontier"):
                self.run_root(frontiers=prefix)
        self.assertEqual(prefix.completed, 0)
        with mock.patch.object(v, "archive_stamp", return_value="other"):
            with self.assertRaisesRegex(ValueError, "changed"):
                self.run_root(frontiers=prefix)
        self.assertIsNone(prefix.sums)


    def test_physical_rows_are_computed_once_across_sibling_pause_and_root(self):
        db = self.db
        paths = v._partition_turns(db)
        self.assertGreater(len(paths), 1)
        reference = self.serial()
        prefix = v.FlopFrontiers(db)
        visited = set()
        original = prefix.commit

        def commit(db, group, result, cancel, rows=None):
            self.assertIsNotNone(rows, "a mixed-depth turn must specify exact physical columns")
            for row in rows:
                key = (group, row)
                self.assertNotIn(key, visited)
                visited.add(key)
            return original(db, group, result, cancel, rows)

        prefix.commit = commit
        stage = []
        with mock.patch.object(v._BranchLayout, "policy", side_effect=AssertionError("used dense branch")), \
             mock.patch.object(v, "_partitioned_bank", side_effect=AssertionError("used serial partitions")):
            with self.assertRaises(InterruptedError):
                v._flop(db, db._position(paths[0]), lambda: len(stage) >= 8, None, prefix,
                        lambda i, n: stage.append(i), True, paths[0])
            self.assertEqual(stage, list(range(8)))
            self.assertEqual(visited, {(i, 0) for i in range(1, 8)})
            self.assertEqual(prefix.completed, 0)
            other = db._position(paths[-1])
            values, actions, *_ = v._flop(db, other, None, None, prefix, None, True, paths[-1])
            self.assertEqual(prefix.through[-1], 49)
            self.assertEqual(prefix.through[0], 7)
            self.assertEqual(len(visited), 56)
            result = self.run_root(frontiers=prefix)
        with mock.patch.object(v, "_MIN_PHYSICAL_CELLS", 2**60):
            target = v._flop(db, other, None, None, v.FlopFrontiers(db), None, True, paths[-1])
        self.assertEqual(values.tobytes(), target[0].tobytes())
        self.assertEqual(actions.tobytes(), target[1].tobytes())
        self.assertEqual(len(visited), 49*len(paths))
        self.assertEqual(result[:3], reference[:3])

    def test_foreground_and_mixed_depth_never_switch_to_whole_bank(self):
        reference = self.serial()
        db = self.db
        paths = v._partition_turns(db)
        self.assertGreater(len(paths), 1)
        prefix = v.FlopFrontiers(db)
        top = v._dense(db, 0, v.Layout(db._tree, trunk=True), None)
        one = v.Replay(db._game, db._tree, top)
        layout = v.Layout(db._tree)
        one.run(layout, 1, v._dense(db, 1, layout, None), projection="summary")
        prefix.commit(db, 1, one.sums[:1], None, (0,))
        self.assertIsNotNone(prefix.through)
        physical = v._physical_turns

        def checked(db, replay, split, frontiers, budget, cancel, progress, scope):
            self.assertIsNotNone(scope)
            self.assertLess(len(scope.missing(1)), len(paths))
            return physical(db, replay, split, frontiers, budget, cancel, progress, scope)

        with mock.patch.object(v, "_physical_turns", new=checked):
            result = self.run_root(frontiers=prefix)
            self.assertEqual(result[:3], reference[:3])
            self.assertIsNone(prefix.through)
            other = v.FlopFrontiers(db)
            pos = db._position(paths[0])
            v._flop(db, pos, None, None, other, None, True, paths[0])
            self.assertIsNotNone(other.through)
            self.assertEqual(other.completed, 0)
