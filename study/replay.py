"""Shared FP64 replay of the saved policy. No training state or CUDA runtime."""
from ctypes import c_int, c_void_p
from itertools import combinations

import numpy as np

from .stream_eval import _template, _library, _frontier, _cancel_callback


class Layout:
    """Map global template rows to one physical board, preserving edge order."""
    def __init__(self, tree, trunk=False, river=None):
        nodes, edges = _template(tree, trunk)
        self.trunk = trunk
        self.starts = np.array([tree.trunk[i].edges[0][1] - tree.ntrunk
                                for i, _, _ in tree.frontier], dtype="<i4")
        if river is not None:
            # Retain turn ancestors only for their exact reach. Their values
            # have all 48 children in storage and are never read from here.
            keep = (nodes[:, 2] == 0) | (nodes[:, 2] == river)
            remap = keep.cumsum() - 1
            nodes = nodes[keep]
            edges[:, 1] = remap[edges[:, 1]]
            self.starts = remap[self.starts].astype("<i4")
            chance = nodes[:, 0] == ord("c")
            nodes[chance, 4] += river - 1
            nodes[chance, 5] = 1
            nodes[nodes[:, 2] == river, 2] = 1
        self.nodes, self.edges = nodes, edges
        self.widths = tree.widths
        self.sizes = np.where(nodes[:, 0] == ord("d"),
                              nodes[:, 5] * np.array(tree.widths)[nodes[:, 1]], 0)
        self.offsets = self.sizes.cumsum() - self.sizes
        self.length = int(self.sizes.sum())
        nodes[:, 7] = self.offsets
        self.rows = [np.flatnonzero(nodes[:, 2] == c) for c in
                     range(1 if trunk else 49 if river is None else 2)]
        self.slots = [self.indices(rows) for rows in self.rows]

    def indices(self, rows):
        sizes = self.sizes[rows]
        return np.arange(sizes.sum(), dtype=np.int32) + np.repeat(
            (self.offsets[rows] - (sizes.cumsum() - sizes)).astype(np.int32), sizes)


class Replay:
    def __init__(self, game, tree, top):
        self.game = game
        self.hands = np.array([*game.masks[0], *game.masks[1]], dtype="<u8")
        self.flop = sum(1 << k for k in game.board)
        raw = np.empty(tree.units[0], "<f4")
        i = 0
        for n in tree.trunk:
            if n.kind == "d":
                size = len(n.edges) * game.widths[n.seat]
                raw[n.offset:n.offset+size] = top[i:i+size]
                i += size
        self.weights = _frontier(game, tree, raw)
        self.sums = np.zeros_like(self.weights)
        self.root = np.zeros(len(self.hands))

    def fork(self):
        # Physical geometry and entry reaches are immutable; reductions are
        # private until the writer joins them in deck order.
        copy = object.__new__(Replay)
        copy.game, copy.hands, copy.flop, copy.weights = self.game, self.hands, self.flop, self.weights
        copy.sums = np.zeros_like(self.sums)
        copy.root = np.zeros_like(self.root)
        return copy

    def run(self, layout, group, strategy, river=None, best=False, *, projection="all", target=None, cancel=None):
        selected = projection == "selected"
        if (projection not in ("all", "rivers", "summary", "selected")
            or (projection == "rivers" and (not group or river is not None or len(self.game.board) != 3))
            or (selected and (group != 0 or type(target) is not int or not 0 <= target < len(layout.nodes)))
            or (not selected and target is not None)):
            raise ValueError("invalid replay projection")
        g = self.game
        if len(g.board) > 3:
            if group:
                boards = [self.flop | (1 << g.cards[group-1])]
                reach = self.weights
            else:
                boards = [self.flop]
                if len(g.board) == 4:
                    boards += [self.flop | (1 << c) for c in g.cards]
                reach = np.array([*g.weights[0], *g.weights[1]], dtype="<f8")
        elif group:
            turn = g.cards[group-1]
            dead = self.flop | (1 << turn)
            boards = [dead | (1 << r) for r in g.cards if r != turn]
            boards = [dead] + (boards if river is None else [boards[river-1]])
            reach = self.weights
        else:
            boards = [self.flop] + [self.flop | (1 << a) | (1 << b)
                                    for a, b in combinations(g.cards, 2)]
            reach = np.array([*g.weights[0], *g.weights[1]], dtype="<f8")
        if (group == 0) != layout.trunk or strategy.shape != (layout.length,) or (
                strategy.dtype != "<f4" or not strategy.flags.c_contiguous):
            raise ValueError("incorrect replay input")
        # Dense replay reads an already decoded policy; its duplicate strategy
        # output was never consumed. Summary mode has no per-node action planes.
        values = np.empty((1 if selected else len(layout.nodes) if projection != "summary" else int(not group),
                           2, len(self.hands)), "<f4")
        actions = (np.empty(int(layout.sizes[target]), "<f4") if selected else
                   np.empty_like(strategy) if projection != "summary" else np.empty(0, "<f4"))
        arrays = (layout.nodes, layout.edges, layout.starts, self.hands,
                  np.array(boards, "<u8"), reach, strategy, self.sums, values, None,
                  actions if projection != "summary" else None, self.root)
        args = (*g.widths, int(not group), len(layout.nodes), len(layout.starts), layout.length,
                len(boards), int(best))
        lib = _library()
        run = lib.replay_selected_bank if selected else lib.replay_projected_bank
        run.argtypes = [c_int]*9 + [c_void_p]*13
        interrupt = _cancel_callback(cancel)
        status = run(*args, target if selected else ("all", "rivers", "summary").index(projection),
                     *(a.ctypes.data if a is not None else None for a in arrays), interrupt)
        if status == 2:
            raise InterruptedError("study replay cancelled")
        if status == 3:
            raise MemoryError("study replay allocation failed")
        if status:
            raise ValueError("invalid replay layout")
        return values, actions
