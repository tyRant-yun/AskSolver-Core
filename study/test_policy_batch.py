"""Compare subtree batching with the original per-decision public archive reader."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np

from . import policy_archive, policy_views
from .test_policy_archive_pipeline import public_spool


class SelectedPolicy(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        frame = public_spool(root / "raw", (8, 13))
        path = root / "policy.rls"
        pin = policy_archive.save_policy(frame, root / "raw", path, {})["manifestSha256"]
        self.db = policy_archive.open_policy(path, pin)
        self.addCleanup(self.db.close)
        t = self.db._tree
        self.ids = [j for j, n in enumerate(t.group, t.ntrunk) if n.kind == "d"]

    def test_physical_order_blockers_and_gaps(self):
        db = self.db
        for group in range(1, 50):
            ids = self.ids if group % 2 else self.ids[::5][::-1]
            expected = np.concatenate([policy_views._node_strategy(db, group, i) for i in ids])
            actual = policy_views._policy_plane(db, group, ids, expected.size, None)
            self.assertEqual(actual.tobytes(), expected.tobytes(), group)

    def test_bounded_reads_cancellation_and_invalid_lengths(self):
        blocks = self.db._blocks
        length = self.db._tree.units[1]
        with mock.patch.object(blocks, "physical_words", wraps=blocks.physical_words) as read:
            plane = policy_views._policy_plane(self.db, 1, self.ids, length, None)
            self.assertLess(read.call_count, len(self.ids))
            self.assertTrue(all(r.args[1] <= 65536 for r in read.call_args_list))
        with self.assertRaises(InterruptedError):
            policy_views._policy_plane(self.db, 1, self.ids, length, lambda: True)
        with self.assertRaises(ValueError):
            policy_views._policy_plane(self.db, 1, self.ids, length + 1, None)
        with self.assertRaises(ValueError):
            policy_views._policy_plane(self.db, 50, self.ids, length, None)
        with mock.patch.object(policy_archive, "MAX_LAYOUT_CACHE_BYTES", 1):
            raw = policy_views._policy_plane(self.db, 1, self.ids[:3],
                sum(len(self.db._node(i).edges) * self.db._game.widths[self.db._node(i).seat]
                    for i in self.ids[:3]), None)
        self.assertEqual(raw.tobytes(), plane[:len(raw)].tobytes())

    def test_selected_rows_never_bridge_unrequested_words_or_cross_the_bounds(self):
        db, blocks = self.db, self.db._blocks
        group = 7
        ids = self.ids[::3] + [self.ids[1], self.ids[0]]
        physical = blocks.physical_words
        with mock.patch.object(blocks, "physical_words", wraps=physical) as single:
            expected = np.concatenate([policy_views._node_strategy(db, group, i) for i in ids])
        # Force both the bounded flush and the large-row fallback.
        with mock.patch.object(policy_views, "_PLANE_WORDS", 32), \
             mock.patch.object(blocks, "physical_words", wraps=physical) as combined:
            actual = policy_views._policy_plane(db, group, ids, len(expected), None)
        self.assertEqual(expected.tobytes(), actual.tobytes())

        def words(calls):
            return [i for call in calls.call_args_list for start, size in [call.args]
                    for i in range(start, start + size)]

        self.assertEqual(words(single), words(combined))
        with self.assertRaisesRegex(ValueError, "plane size"):
            policy_views._policy_plane(db, group, ids, len(expected)-1, None)
        with mock.patch.object(blocks, "physical_words", wraps=physical) as read:
            with self.assertRaises(InterruptedError):
                policy_views._policy_plane(db, group, ids, len(expected), lambda: read.called)
            self.assertEqual(read.call_count, 1)

    def test_corrupt_physical_chunk_never_produces_a_value(self):
        blocks = self.db._blocks
        get = blocks._raw_chunk

        def corrupt(index):
            data, size, digest = get(index)
            return bytes([data[0] ^ 1]) + data[1:], size, digest

        with mock.patch.object(blocks, "_raw_chunk", side_effect=corrupt):
            with self.assertRaisesRegex(ValueError, "corrupt policy chunk"):
                policy_views._policy_plane(self.db, 1, self.ids, self.db._tree.units[1], None)
