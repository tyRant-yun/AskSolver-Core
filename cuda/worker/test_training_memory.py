"""Host-only tests for the packed worker's graph and allocation lifetimes."""
from contextlib import ExitStack
from ctypes import c_uint64
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock, patch


def load_training():
    # Importing the real driver loads nvcuda.dll even before making a context.
    driver = Mock(Q=c_uint64)
    spec = spec_from_file_location("isolated_training", Path(__file__).with_name("training.py"))
    module = module_from_spec(spec)
    with patch.dict(sys.modules, driver=driver):
        spec.loader.exec_module(module)
    return module


class Allocations:
    def __init__(self):
        self.buffers = []
        self.bytes = dict(owned=0)

    def zeros(self, n):
        p = c_uint64(2**35 + len(self.buffers) * 2**32)
        self.buffers.append(p)
        self.bytes["owned"] += n * 4
        return p

    def sync(self):
        pass


class PackedBanks(unittest.TestCase):
    def test_whole_banks_at_boundary_and_above_limit(self):
        mod, d = load_training(), Allocations()
        size = (256 << 20) // 4
        counts = [3, 1, size - 4, size + 1, 1, 7]
        views, bases = mod._packed_banks(d, counts)
        self.assertEqual(bases, d.buffers)
        x, y, z = (p.value for p in bases)
        self.assertEqual([p.value for p in views], [x, x + 12, x + 16, y, z, z + 4])
        self.assertEqual(d.bytes["owned"], 4 * sum(counts))
        with self.assertRaises(ValueError):
            mod._packed_banks(d, [1, 0])
        self.assertEqual(bases, d.buffers)

    def test_export_frees_allocations_not_views_and_keeps_odd_padding(self):
        mod, d = load_training(), Allocations()
        solver = mod.Solver.__new__(mod.Solver)
        solver.tree = SimpleNamespace(e6m9=True, units=[3], infos=[(0,), (5,), (2,)])
        solver.d, solver.stream = d, Mock()
        solver._audit_cleanup = ExitStack()
        closed = []
        solver._audit_cleanup.callback(closed.append, "audits")
        static = d.zeros(2)
        solver.e = SimpleNamespace(base=1, static=d.bytes.copy(), monitor=Mock(), sample=Mock())
        solver.reg, _ = mod._packed_banks(d, [3, 1, 3, 1])
        solver.avg, solver._average_bases = mod._packed_banks(d, [3, 1, 3, 1])
        arena = d.zeros(99)
        freed = []

        def free(name, sig, p):
            self.assertEqual(closed, ["audits"])
            freed.append((name, p.value))

        mod.call.side_effect = free
        solver.retain_averages()
        self.assertEqual(freed, [("cuMemFree_v2", arena.value), ("cuMemFree_v2", solver.reg[0].value)])
        self.assertEqual(d.buffers, [static, *solver._average_bases])
        self.assertEqual(d.bytes["owned"], 4 * (2 + 3 + 1 + 3 + 1))
        self.assertEqual(solver.e.monitor.owned, d.bytes["owned"])
        self.assertIsNone(solver.stream)
        with self.assertRaises(ValueError):
            solver.retain_averages()

    def test_first_checkpoint_direct_then_four_ordered_graphs(self):
        mod = load_training()
        solver = mod.Solver.__new__(mod.Solver)
        solver.e, solver.d, solver.stream = Mock(), Mock(), Mock()
        solver._audit_streams, solver._audit_cleanup = {}, ExitStack()
        solver._audit_jobs = lambda s, best: iter([(s, best, 1), (s, best, 2)])
        solver._repeat_audit = False
        graphs = [Mock() for _ in range(4)]
        mod.ScheduledStream.side_effect = graphs
        keys = [(s, best) for best in (False, True) for s in (0, 1)]
        for _ in range(3):
            for key in keys:
                solver._audit_pass(*key)
            solver._repeat_audit = True
        self.assertEqual(solver.d.launch.call_count, 8)
        solver.close()
        for graph, key in zip(graphs, keys, strict=True):
            graph.capture.assert_called_once_with(list(solver._audit_jobs(*key)), 1)
            self.assertEqual(graph.submit.call_count, 2)
            graph.close.assert_called_once_with()
        solver.stream.close.assert_called_once_with()
        solver.e.free.assert_called_once_with()

    def test_failed_capture_never_submits_and_closes_before_export(self):
        mod = load_training()
        solver = mod.Solver.__new__(mod.Solver)
        solver.e, solver.stream = Mock(), Mock()
        solver._audit_streams, solver._audit_cleanup = {}, ExitStack()
        solver._audit_jobs = lambda s, best: iter([1])
        solver._repeat_audit = True
        graph = mod.ScheduledStream.return_value
        graph.capture.side_effect = RuntimeError("capture failed")
        with self.assertRaisesRegex(RuntimeError, "capture failed"):
            solver._audit_pass(0, True)
        solver.close()
        self.assertFalse(solver._audit_streams)
        graph.submit.assert_not_called()
        graph.close.assert_called_once_with()

    def test_close_to_budget_or_long_graph_keeps_direct_passes(self):
        mod = load_training()
        solver = mod.Solver.__new__(mod.Solver)
        solver.d = SimpleNamespace(budget=1000 * mod.MIB)
        solver.tree = SimpleNamespace(e6m9=True, estimate=solver.d.budget)
        solver.train = range(1000)
        self.assertFalse(solver._can_reuse_audits())
        solver.tree.estimate -= 256 * mod.MIB
        self.assertTrue(solver._can_reuse_audits())
        solver.train = range(8193)
        self.assertFalse(solver._can_reuse_audits())
        solver.train = range(1000)
        solver.tree.e6m9 = False
        self.assertFalse(solver._can_reuse_audits())


class DealRoutes(unittest.TestCase):
    def test_only_same_seat_choices_write_forward_rows(self):
        from game import Game, Tree
        import resident_layout as layout
        from test_resident_layout import fixture

        spec = spec_from_file_location("route_builder", Path(__file__).with_name("river_fast.py"))
        mod = module_from_spec(spec)
        with patch.dict(sys.modules, driver=Mock(), training=load_training()):
            spec.loader.exec_module(mod)

        for shared in (False, True):
            raw = fixture()
            if not shared:
                raw["ranges"][0]["AdKd"] = .35
            g = Game(raw)
            t = layout.prepare(g, Tree(g), True, True, auto_layout=True, auto_compact=True)
            if not shared:
                self.check_routes(t, mod.routes)
                # Complete subtrees with offsets, as used by a capped worker.
                layout._batch(t)
            self.check_routes(t, mod.routes)

    def check_routes(self, t, routes):
        start = t.ntrunk + t.pad
        batches = getattr(t, "batches", [(0, len(t.group), t.frontier)])
        for seat in (0, 1):
            for lo, hi, frontier in batches:
                pad = t.pad - lo
                nodes = t.group[lo:hi]
                own, opp, needed, dest, depth = routes(t, nodes, start, pad, frontier, seat)
                counts = {}
                for i, _, _ in frontier:
                    j = t.trunk[i].edges[0][1] + pad
                    counts[j] = [0, 0]
                    self.assertEqual((own[j], opp.get(j, j)), (i, i))
                writes = [set(), set()]
                for i, node in enumerate(nodes, start):
                    count = counts[i].copy()
                    if node.kind == "d":
                        self.assertEqual(depth[i], count[node.seat])
                        count[node.seat] += 1
                    for _, child in node.edges:
                        j = child + pad
                        counts[j] = count
                        mine = node.kind == "d" and node.seat == seat
                        if not mine:
                            self.assertEqual(own[i], own[j])
                        if mine or node.kind == "c":
                            self.assertEqual(opp.get(j, j), opp.get(i, i))
                        if node.kind != "d" or (mine and j not in needed):
                            continue
                        row = dest.get(j, j) if mine else opp.get(j, j)
                        self.assertTrue(start <= row < start + len(nodes))
                        self.assertNotIn(row, writes[node.seat])
                        writes[node.seat].add(row)
                        self.assertEqual(row, own[j] if mine else opp.get(j, j))


if __name__ == "__main__":
    unittest.main()
