"""Unraked G6 training and FP64 G4 evaluation. No dependency on benchmarks."""
from game import HERE, check as require
from driver import U, Q
from training import Engine, ptr

def _tables(hands, opp, columns):
    import numpy as np

    h, v = len(hands), len(opp)
    require(0 < min(h, v) and max(h, v) <= 800, "ART8 river width")
    index, segments, query = (np.frombuffer(c, dtype="<u4") for c in columns)
    stride = 3 * v + 53
    index = index.reshape(-1, stride)
    n = len(index)
    seg = segments.reshape(n, 53, 2)
    q = query.reshape(n, h, 6)
    start, size = seg[:, :, 0], seg[:, :, 1]
    require(index.max() < v and start.max() < stride and size.max() <= v
            and not start[:, 0].any() and (start + size).max() < stride
            and (size[:, 1:].sum(axis=1) == 2 * size[:, 0]).all()
            and (start[:, 1:] == (start + size + 1)[:, :-1]).all(), "bad river lists")

    # G3 reads three consecutive hands per lane. Padding aliases wt[v] = 0.
    words = (v + 2) // 3
    compact = np.zeros((n, words + v + 26), dtype="<u4")
    ids = np.full((n, 3 * words), v, dtype="<u4")
    ids[:, :v] = np.where(np.arange(v) < size[:, :1], index[:, 1:v+1], v)
    compact[:, :words] = ids[:, ::3] | ids[:, 1::3] << 10 | ids[:, 2::3] << 20
    # The 52 blocker lists include their own sentinels. Their prefix positions
    # are unchanged, only the physical ID stream moves and narrows to uint16.
    cols = np.arange(2*v + 52) + start[:, 1:2]
    compact.view("<u2")[:, 2*words:] = np.take_along_axis(index, cols, axis=1)
    meta = seg.copy()
    meta[:, 1:, 1] |= (start[:, 1:] - start[:, 1:2] + 2*words) << 16

    # An aligned uint4 replaces six query words plus a separate hero load.
    # Packed prefix coordinates use 12 bits each (3 * 800 + 53 < 4096).
    a = [(m & -m).bit_length() for m in hands]
    b = [m.bit_length() for m in hands]
    pos = {m: i for i, m in enumerate(opp)}
    require(all(0 < x < y <= 52 for x, y in zip(a, b)), "bad hand")
    out = np.empty((n, h, 4), dtype="<u4")
    out[:, :, 3] = [x | y << 6 | pos.get(m, v) << 12 for x, y, m in zip(a, b, hands)]
    live = q[:, :, 1] != 0
    require(q.max() < stride and not q[~live].any(), "bad river query")
    for j, card in enumerate(([0], a, b)):
        lo, hi = q[:, :, j], q[:, :, j+3]
        base = start[:, card]
        end = base + size[:, card]
        high = np.where(hi == base, end, hi - 1)
        require((~live | ((base <= lo) & (lo <= high) & (high <= end))).all(),
                "bad prefix boundary")
        if j == 0:
            # The last partial triple can round differently from warp carry.
            high = np.where(hi == 0, stride, high)
        out[:, :, j] = np.where(live, lo | high << 12, 0)
    return [x.tobytes() for x in (compact, meta, out)]



class RiverEngine(Engine):
    def __init__(self, game, ranks, monitor, d, *, fused):
        from copy import copy
        packed = copy(ranks)
        packed.lookup = [_tables(game.masks[s], game.masks[1-s], ranks.lookup[s]) for s in (0, 1)]
        super().__init__(game, packed, monitor, d, dcfr=True, compact=True)
        self.fused_reach = fused
        kernels = HERE / "kernels"
        river = d.module(kernels / "g6.ptx")
        self.frozen_show = d.function(river, "showdown")
        self.train_show = d.function(river, "showdown_train")
        if fused:
            m = d.module(kernels / "fused_reach.ptx")
            self.packed_propagate = d.function(m, "reach_train")
            self.packed_avg_propagate = d.function(m, "reach_avg")
            self.collect_rivers = d.function(m, "collect_rivers")
            self.sync_turn = d.function(m, "sync_turn")
            self.reduce_update = d.function(m, "reduce_update")
        # One immutable terminal template per batch. Word one selects
        # the reach source, the last word indexes the group's dead masks.
        raw = (kernels / "fold.ptx").read_text("ascii")
        for old, new in (
            ("mul.lo.u32 %r5,%r4,%r1;", "ld.global.u32 %r5,[%d8+4];\nmul.lo.u32 %r5,%r5,%r1;"),
            (".param .u32 nv)", ".param .u32 nv, .param .u64 dead)"),
            ("ld.global.u64 %d9,[%d8+16];", """ld.global.u64 %d9,[%d8+16];
ld.param.u64 %d20,[dead];
add.u64 %d20,%d20,%d9;
ld.global.u64 %d9,[%d20];""")):
            require(raw.count(old) == 1, "fold ABI")
            raw = raw.replace(old, new)
        self.fold_group = d.function(d.module_data(raw.encode("ascii")), "fold_block")
        self.boards = {}

    def showdown_scratch(self, width):
        return None

    def terminals(self, solver, seat, nodes, start, turn, key, alias):
        import struct
        cache = solver.shared
        if turn not in self.boards:
            cards = [r for r in self.cards if r != turn]
            dead = [1 << turn] + [(1 << turn) | (1 << r) for r in cards]
            rank = [self.pair[tuple(sorted((turn, r)))] for r in cards]
            if hasattr(solver.tree, "rivers"):
                k = solver.tree.sharing.cards.index(turn)
                for i in solver.tree.rivers.get(k, ((),))[0]:
                    rank[i] = 0xffffffff
            self.boards[turn] = self.d.upload(Q, dead), self.d.upload(U, rank)
        dead, rank = self.boards[turn]
        if ("leaf", key) not in cache:
            folds, shows = bytearray(), bytearray()
            for i, node in enumerate(nodes, start):
                source = alias.get(i, i)
                pay = node.amount / (45 * (44 if node.card >= 0 else 1))
                if node.kind == "s":
                    shows.extend(struct.pack("<IIf", i, node.card | (source << 11), pay))
                elif node.kind == "f":
                    folds.extend(struct.pack("<IIIfQ", i, source, 0,
                                             -pay if node.seat == seat else pay, 8*(1+node.card)))
            cache["leaf", key] = [(self.upload(bytes(data)) if data else None, len(data)//size)
                                  for data, size in ((folds, 24), (shows, 12))]
        (fold, nf), (show, ns) = cache["leaf", key]
        h, v = self.widths[seat], self.widths[1-seat]
        val, reach = solver.val, solver.opp[1-seat]
        for lo in range(0, nf, 60000):
            yield self.d.invocation(self.fold_group, 64, min(nf-lo, 60000), val, reach,
                                    ptr(fold, lo*24), self.hand[seat], self.hand[1-seat],
                                    *self.fold_args[seat], U(h), U(v), dead)
        for lo in range(0, ns, 40960):
            yield self.d.invocation(self.frozen_show, 64, min(ns-lo, 40960), val, reach,
                                    *self.lookup[seat], U(h), U(v), ptr(show, lo*12),
                                    self.hand[1-seat], rank)

    def training_group(self, solver, s, group, f, terms, back, own, updates):
        yield from f
        for job in terms:
            if job[0] is self.frozen_show:
                yield self.d.invocation(self.train_show, 64, job[2], *job[3])
            else:
                yield job
        if not self.fused_reach:
            yield from back
            yield from own
            yield from updates
            return
        # The opponent lanes are dead. Finish propagating the old policy
        # before writing any of the new regrets, including across depths.
        yield from own
        for job in back:
            if job[0] is self.packed_reduce_level:
                val, _, rows, edges, reg, width, _, _, inverse, mapper, _ = job[3]
                inverse = solver.writer_maps.get((s, group), inverse)
                yield self.d.invocation(self.reduce_update, self.widths[s], job[2],
                                        val, rows, edges, reg, solver.avg[group],
                                        solver.own[s], width, inverse, mapper, solver.ctr)
            else:
                yield job


def routes(t, nodes, start, pad, frontier, seat):
    """Redirect unweighted copies within one complete frontier batch.

    A deal changes the live lanes, not their weights. Fused distribution
    zeroes blocked children via the inverse map. Folds test both public
    masks and G6's rank and blocker lists contain only live opponents.
    The same-hand correction is read only for a live hero. Thus either
    seat can read the last weighted row, including a flop trunk prefix.
    """
    own = {t.trunk[i].edges[0][1] + pad: i for i, _, _ in frontier}
    opp = own.copy()
    needed = set()
    depth, ready = {}, {}
    for i, node in enumerate(nodes, start):
        if node.kind not in "dc":
            continue
        mine = node.kind == "d" and node.seat == seat
        if mine:
            needed.add(own[i])
        # Only earlier choices by this seat produce its reach. Dispatch
        # independent parents together even across public decision depths.
        if node.kind == "d":
            src = own[i] if mine else opp.get(i, i)
            depth[i] = ready.get(src, 0)
        for _, child in node.edges:
            j = child + pad
            if node.kind == "d":
                ready[j] = depth[i] + 1
            own[j] = j if mine else own[i]
            if mine or node.kind == "c":
                opp[j] = opp.get(i, i)
    own_dst = {}
    if hasattr(t, "writers"):
        # Only materialized rows get addresses. Alias sources earlier in
        # traversal order, preserving the independent trunk reach prefixes.
        live = {i: start+j for j, i in enumerate(
            i for i in range(start, start+len(nodes)) if i not in opp)}
        for i in range(start, start+len(nodes)):
            src = opp.get(i, i)
            opp[i] = live[src] if src >= start else src
        own_dst = {i: start+j for j, i in enumerate(sorted(i for i in needed if i >= start))}
        own = {i: own_dst.get(src, src) for i, src in own.items()}
    return own, opp, needed, own_dst, depth


def parent_row(rows, src, children, slot, width, needed=None, dest=None):
    dst = [(dest.get(j, j) if dest else j)*width if needed is None or j in needed else 0
           for j in children]
    if any(dst):
        rows.extend((src*width, ((slot+1) << 8) | len(dst), *dst, *([0]*(11-len(dst)))))
