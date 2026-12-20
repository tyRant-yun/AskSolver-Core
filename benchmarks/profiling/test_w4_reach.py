"""Offline W4 adapter and FP32 differential tests."""

import ctypes as C
from pathlib import Path
from types import SimpleNamespace as Obj
import unittest
import numpy as np

from w4_reach import SOURCE, install, layer_plan

PTX = SOURCE.with_suffix(".ptx")


def pair(edge, parent, regret):
    """Compare a repeated sum per edge with a single sum per parent."""
    def norm(values):
        total = np.float32(0)
        for value in values:
            total = np.float32(total + value)
        return total
    values = np.fmax(regret, np.float32(0))
    uniform = np.float32(1) / np.float32(len(values))
    def emit(a, total):
        return np.float32(parent * (values[a] / total if total > 0 else uniform))
    ref, candidate = [], []
    total = norm(values)
    for a in range(len(values)):
        if edge == "copy":
            ref.append(parent)
            candidate.append(parent)
        elif edge == "dead":
            ref.append(np.float32(0))
            candidate.append(np.float32(0))
        else:
            ref.append(emit(a, norm(values)))
            candidate.append(emit(a, total))
    return np.array(ref, dtype="<f4").tobytes(), np.array(candidate, dtype="<f4").tobytes()


class Tests(unittest.TestCase):
    def test_rounding(self):
        rng = np.random.default_rng(451671)
        for arity in (1, 2, 3, 4, 5, 9):
            for edge in ("copy", "dead", "weighted"):
                for parent in map(np.float32, (0, -0.0, 2**-149, .314159)):
                    for values in (np.full(arity, -1, dtype=np.float32),
                                   np.full(arity, -0.0, dtype=np.float32),
                                   rng.normal(size=arity).astype(np.float32),
                                   rng.uniform(0, 1, arity).astype(np.float32)):
                        a, b = pair(edge, parent, values)
                        self.assertEqual(a, b)

    def test_graph(self):
        U, Q = C.c_uint, C.c_uint64
        candidate, packed, chance = object(), object(), object()
        def invoke(fn, width, rows, *args):
            return fn, (width + 63) // 64, rows, args, None
        class Stream:
            def capture(self, sequence, chunk):
                self.graph = list(sequence)
        class Solver:
            def __init__(self, e, tree, weights):
                self.e, self.tree, self.shared = e, tree, {}
                self.train, self.frozen = [], []
                self.scratch = (Q(10000), 100)
                for group in range(1, 3):
                    fw, own = self.part(0, group, tree.group, 5)
                    self.train += fw + own
                    self.frozen.append([(fw, [], group)])
                if getattr(e, "tile", False):
                    self.train.append(invoke(object(), 1, 1, self.scratch[0]))
                self.stream = training.ScheduledStream()
                self.stream.capture(self.train, 1)
            def part(self, s, g, nodes, c):
                def make(w):
                    return invoke(packed, w, 5, Q(100), Q(200), Q(300),
                                  U(w), U(1), Q(400), Q(500), U(0))
                return [make(451), invoke(chance, 451, 2)], [make(671)]
        training = Obj(U=U, Q=Q, Solver=Solver, ScheduledStream=Stream, ptr=lambda p, n: Q(p.value+n),
                       ints=lambda words: bytes(4 * len(words)))
        uploads = []
        e = Obj(dcfr=True, widths=[671, 451], packed_propagate=packed,
                d=Obj(write=lambda kind, ptr, words: uploads.append((ptr.value, words)), invocation=invoke, module_data=lambda data: object(),
                      function=lambda m, name: candidate))
        nodes = [Obj(kind="d", depth=3, edges=[(0, 4), (1, 5)]),
                 Obj(kind="d", depth=3, edges=[(0, 6), (1, 7), (2, 8)])]
        nodes += [Obj(kind='s', depth=4)] * 7
        t = Obj(group=nodes, pad=0, trunk=[])
        self.assertEqual(layer_plan(nodes, 0), [([0, 2], 5)])
        digest = install(training, PTX)
        solver = Solver(e, t, None)
        self.assertEqual([j[0] for j in solver.train], [candidate, chance, candidate] * 2)
        self.assertEqual([j[0] for group in solver.frozen for f, _, _ in group for j in f], [packed, chance] * 2)
        self.assertEqual(solver.train, solver.stream.graph)
        self.assertEqual(solver.train[0][2], 2)
        self.assertEqual([x.value for x in solver.train[0][3]], [100, 200, 300, 451, 400, 500, 10000])
        self.assertEqual(uploads, [(10000, [0, 2])])
        self.assertEqual(solver.w4_reach, dict(sha256=digest, old_launches=4, launches=4,
                                             edge_rows=20, parent_rows=8, descriptor_bytes=8))
        with self.assertRaisesRegex(ValueError, "already installed"):
            install(training)
        e.tile = True
        with self.assertRaisesRegex(ValueError, "unused tile scratch"):
            Solver(e, t, None)
        e.dcfr = False
        with self.assertRaisesRegex(ValueError, "packed DCFR"):
            Solver(e, t, None)


if __name__ == "__main__":
    unittest.main()
