"""Small non-solver checks for the lossless CPU Full save profiling slice."""
import io
from unittest import TestCase, mock
from types import SimpleNamespace

import numpy as np

from . import codec, parallel_full
from .capacity import Sink


class Probe(TestCase):
    def test_contiguous_buffer_preserves_river_frame_bytes(self):
        # No real policy or hand data. Include an empty slice and raw FP32 bytes.
        for words in ([], [0, 1, 0x80000000, 0x3f800000, 0x7fc00000]):
            plane = np.array(words, dtype="<u4").view("u1").reshape(-1, 4).T.copy()
            old = parallel_full._pack_river(plane, direct=False, buffer_input=False)
            new = parallel_full._pack_river(plane, direct=False, buffer_input=True)
            self.assertEqual(old, new)
            self.assertEqual(codec.unpack(new, plane.nbytes), plane.tobytes())
            self.assertEqual(parallel_full._pack_river(plane, direct=True, buffer_input=False),
                             codec.pack(plane, level=1))

    def test_group_scratch_preserves_frames_across_empty_and_unequal_banks(self):
        # Use bit patterns to catch accidental normalization (including signed zero).
        scratch = np.empty(20, "u1")
        patterns = np.array([1, 0x80000000, 0x3f800000, 0x7fc00000, 0], "<u4")
        expected, frames = [], []
        for count in (1, 0, 5, 2, 4):
            raw = patterns[:count].view("<f4")
            baseline = raw.view("u1").reshape(-1, 4).T.copy().tobytes()
            expected.append(baseline)
            plane = parallel_full._river_plane(raw, scratch)
            self.assertTrue(plane.flags.c_contiguous)
            if count:
                self.assertTrue(np.shares_memory(plane, scratch))
            frames.append(parallel_full._pack_river(plane, direct=False, buffer_input=True))
            self.assertEqual(frames[-1], codec.pack(baseline, level=5))
        scratch.fill(0xff)
        for frame, reference in zip(frames, expected, strict=True):
            self.assertEqual(codec.unpack(frame, len(reference)), reference)

    def test_profiled_queue_preserves_order_hashes_and_reduction(self):
        class Encoder:
            def __init__(self, *_):
                self.length = 1
            def evaluate(self, group, raw, *, buffer_input=False, timings=None):
                self.assert_modes(buffer_input, timings)
                if timings is not None:
                    timings["group_native_eval_task_s"] = 2.
                return np.array([[group], [group*2.]]), [(b"x", str(group))]
            @staticmethod
            def assert_modes(buffer_input, timings):
                assert buffer_input == (timings is not None)
        class MemorySink:
            def __init__(self):
                self.data = []
            def check(self):
                pass
            def write_block(self, data):
                self.data.append(data)
        tree = SimpleNamespace(infos=[(1,)])
        def run(timings):
            sink = MemorySink()
            ev, br = [SimpleNamespace(sums=np.zeros(1)) for _ in range(2)]
            completed = []
            with mock.patch.object(parallel_full, "Encoder", Encoder):
                index, workers, _ = parallel_full.write_groups(
                    sink, tree, ev, br, 2, lambda group: group, completed.append,
                    timings=timings)
            return index, workers, completed, sink.data, ev.sums.tolist(), br.sums.tolist()
        timings = {}
        self.assertEqual(run(None), run(timings))
        self.assertEqual(timings["group_native_eval_task_s"], 49*2.)
        self.assertIn("group_pipeline_wall_s", timings)
        self.assertIn("group_write_wall_s", timings)
        self.assertIn("group_wait_wall_s", timings)

    def test_manifest_spans_preserve_bytes_and_sync(self):
        class MemoryFile(io.BytesIO):
            def fileno(self):
                return 1
        def finish(timings):
            fp = MemoryFile()
            sink = Sink(fp, {"writableBytes": 1024}, None)
            with mock.patch("study.capacity.os.fsync") as sync:
                digest = sink.finish({"layout": "synthetic"}, timings=timings)
            sync.assert_called_once_with(1)
            return digest, fp.getvalue()
        timings = {}
        self.assertEqual(finish(None), finish(timings))
        self.assertEqual(set(timings), {"manifest_encode_hash_wall_s",
                                        "manifest_write_wall_s",
                                        "flush_wall_s", "fsync_wall_s"})
        self.assertTrue(all(x >= 0 for x in timings.values()))
