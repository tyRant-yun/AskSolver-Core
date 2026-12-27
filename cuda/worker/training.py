"""Dense two-bank CFR+ on pinned CUDA kernels. Descriptors, ranks and both banks stay on GPU."""

import ctypes as C
import math
import struct
from array import array
from contextlib import ExitStack
from itertools import combinations
from time import perf_counter as now

from driver import F, P, Q, ScheduledStream, U, Z, call
from game import HERE, MAX_ROUNDS, MIB, check, joint, round_limit


def ptr(p, b):
    return Q(p.value + b)


def ints(values):
    return array("I", values).tobytes()


SHOWDOWN_BATCH = 1024


def _packed_banks(driver, sizes):
    """Group whole banks by lifetime, without changing per-bank word padding.

    WDDM can round every multi-MiB allocation up by almost 2 MiB. Keep
    regret and average in separate slabs so export can drop all regrets.
    A large single bank stays intact; no kernel ever spans two allocations.
    Only the bases returned by zeros() are registered for cuMemFree.
    """
    limit = (256 << 20) // 4
    check(sizes and all(n > 0 for n in sizes), "invalid policy bank size")
    views, bases = [], []
    start = 0
    while start < len(sizes):
        end = start + 1
        total = sizes[start]
        while end < len(sizes) and total + sizes[end] <= limit:
            total += sizes[end]
            end += 1
        base = driver.zeros(total)
        bases.append(base)
        offset = 0
        for words in sizes[start:end]:
            views.append(ptr(base, offset))
            offset += 4 * words
        start = end
    return views, bases


class Engine:
    def __init__(self, game, ranks, monitor, d, dcfr=False, compact=False):
        self.dcfr = dcfr

        def module(path):
            if not dcfr:
                return d.module(path)
            if compact:
                from e6m9 import image
            else:
                from discount import image
            return d.module_data(image(path))
        self.monitor = monitor
        self.board, self.masks, self.initial = game.board, game.masks, game.weights
        self.widths = list(map(len, self.masks))
        self.cards = [c for c in range(52) if c not in self.board]
        self.pair = {pair: k for k, pair in enumerate(combinations(self.cards, 2))}
        self.d = d
        d.budget = min(d.budget, monitor.limit)
        mods = {}
        for file, names in [
            ("resident-river-traverse", "propagate reduce_level"),
            ("resident-river-cfr-plus", "tick_round update_cfr_plus_counter"),
            ("resident-turn-traverse", "forward_cards"),
            ("resident-flop-fixed", "reduce_flop_cards"),
            ("fold", "fold_block"),
            ("tile", "parallel gather"),
            ("audit", "audit_br"),
        ]:
            path = (HERE / "kernels") / (file + ".ptx")
            mods[file] = module(path)
            for name in names.split():
                setattr(self, name, d.function(mods[file], name))
        m = module(HERE / "kernels/packed.ptx")
        for name in (
            "propagate",
            "reduce_level",
            "update_cfr_plus",
            "avg_propagate",
            "avg_reduce_level",
        ):
            setattr(self, "packed_" + name, d.function(m, name))
        self.hand = [d.upload(Q, ms) for ms in self.masks]
        self.lookup = []
        self.fold_args = []
        for s in (0, 1):
            self.lookup.append([self.upload(x) for x in ranks.lookup[s]])
            a, b = self.masks[s], self.masks[1 - s]
            pos = {m: i for i, m in enumerate(b)}
            index, offset, hero = [], [0], []
            for i in range(52):
                index.extend(j for j, m in enumerate(b) if m & (1 << i))
                offset.append(len(index))
            for m in a:
                hero.extend(
                    [(m & -m).bit_length() - 1, m.bit_length() - 1, pos.get(m, len(b))]
                )
            self.fold_args.append([self.upload(ints(x)) for x in (hero, offset, index)])
        self.static = d.bytes.copy()
        self.base = len(d.buffers)

    def showdown_scratch(self, width):
        # Driver.zeros counts 32-bit words. Two FP64 scans per descriptor.
        words = SHOWDOWN_BATCH * 4 * (3 * width + 53)
        return self.d.zeros(words), words

    def showdown_jobs(
        self, seat, val, reach, desc, count, *, scratch=None, backend="tile", candidate=None
    ):
        """Build ordered launches. Only tile requires (pointer, capacity in words)."""
        check(seat in (0, 1) and count >= 0, "invalid showdown seat or row count")
        h, v = self.widths[seat], self.widths[1 - seat]
        check(1 <= h <= 1176 and 1 <= v <= 1176, "invalid showdown width")
        idx, segments, query = self.lookup[seat]
        stride = 3 * v + 53
        if backend == "showdown":
            check(candidate, "missing showdown candidate")
        else:
            check(backend == "tile" and candidate is None, "invalid showdown backend")
            check(
                scratch and scratch[0] and scratch[1] >= min(count, SHOWDOWN_BATCH) * 4 * stride,
                "missing or undersized showdown scratch",
            )
        inv = self.d.invocation
        jobs = []
        for lo in range(0, count, SHOWDOWN_BATCH):
            size = min(SHOWDOWN_BATCH, count - lo)
            rows = ptr(desc, lo * 12)
            if backend == "showdown":
                # Driver and ScheduledStream both launch 64 threads per block.
                jobs.append(
                    inv(candidate, 64, size, val, reach, idx, segments, query, U(h), U(v), rows)
                )
            else:
                tmp = scratch[0]
                jobs.append(
                    inv(self.parallel, 256, size, tmp, reach, idx, segments, U(v), U(stride), rows)
                )
                jobs.append(inv(self.gather, h, size, val, tmp, query, U(h), U(stride), rows))
        return jobs

    def upload(self, data):
        n = len(data)
        p = self.d.alloc(n)
        call("cuMemcpyHtoD_v2", [Q, P, Z], p, C.c_char_p(data), n)
        self.d.bytes["upload"] += n
        return p

    def pull(self, p, n):
        out = array("f", [0]) * n
        call("cuMemcpyDtoH_v2", [P, Q, Z], P(out.buffer_info()[0]), p, n * 4)
        self.d.bytes["diagnostic_readback"] += n * 4
        return out

    def free(self):
        d = self.d
        d.sync()
        while len(d.buffers) > self.base:
            call("cuMemFree_v2", [Q], d.buffers.pop())
        d.bytes = self.static.copy()

    def sample(self):
        free, allmem = Z(), Z()
        call(
            "cuMemGetInfo_v2",
            [C.POINTER(Z), C.POINTER(Z)],
            C.byref(free),
            C.byref(allmem),
        )
        self.monitor.check()
        delta = self.d.free_at_start - free.value
        check(
            delta < self.monitor.cap and free.value > 512 * MIB,
            ("free memory guard", delta, free.value, self.d.free_at_start),
        )
        return delta


class Solver:
    def __init__(self, e, tree, weights):
        self.e, self.tree, self.w = e, tree, weights
        self.joint = joint(e.masks, weights)
        self.d = d = e.d
        check(self.joint > 0 and tree.widths == e.widths, "input mismatch")
        check(tree.estimate <= d.budget, "preflight budget exceeded")
        self.start = now()
        self.rounds = 0
        self.delay = 0
        self.train_s = 0.0
        self.stream = None
        self._audit_streams = {}
        self._audit_cleanup = ExitStack()
        self._repeat_audit = False
        self.peak = 0
        self.reg, self.avg = [], []
        self.opp, self.own = [], []
        self.ctr = d.zeros(1)

        packed = getattr(tree, "e6m9", False)
        if packed:
            from e6m9 import words
            sizes = [tree.units[0], *(words(n) for n, *_ in tree.infos)]
            self.reg, _ = _packed_banks(d, sizes)
            self.avg, self._average_bases = _packed_banks(d, sizes)
        else:
            self.reg.append(d.zeros(tree.units[0]))
            self.avg.append(d.zeros(tree.units[0]))
        self.lookup = [((), ())]
        self.writer_maps = {(s, k+1): e.upload(x.tobytes())
                            for (k, s), x in getattr(tree, "writers", {}).items()}
        self.river_maps = {}
        for n, _, index, inverse in tree.infos:
            k = len(self.lookup)-1
            if k in getattr(tree, "rivers", {}):
                _, gpu = tree.rivers[k]
                inverse = [data[0] for data in gpu]
                for s, (_, lookup, sync, offsets) in enumerate(gpu):
                    self.river_maps[s, k+1] = e.upload(lookup.tobytes())
            if not packed:
                self.reg.append(d.zeros(max(n, 1)))
                self.avg.append(d.zeros(max(n, 1)))
            self.lookup.append(
                [
                    (e.upload(x.tobytes()), e.upload(y.tobytes() or bytes(8)), U(0))
                    for x, y in zip(inverse, index)
                ]
            )
        space = d.zeros(tree.reach_words)
        stride = 4 * max(e.widths) * tree.ntrunk
        for s, n in enumerate(e.widths):
            # Physical lanes only. The lists below stay in logical seat order.
            lane = tree.reach_lanes[s]
            x, y = ptr(space, lane * stride), ptr(space, (lane + 2) * stride)
            d.write(F, x, weights[s])
            d.write(F, y, [1.0] * n)
            self.opp.append(x)
            self.own.append(y)
        h = max(e.widths)
        self.val = d.zeros(tree.n * h)
        self.scratch = e.showdown_scratch(h)
        self.train = [d.invocation(e.tick_round, 1, 1, self.ctr)]
        self.frozen = []
        for s in (0, 1):
            # Descriptors common to all cards. Only blocker, payout and chance descriptors change.
            self.shared = {}
            trunk = self.part(s, 0, tree.trunk, None)
            groups = []
            sharing = getattr(tree, "sharing", None)
            for k, c in enumerate(e.cards):
                if sharing:
                    if c not in sharing.cards:
                        continue
                    k = sharing.indices[k]
                e.monitor.check()
                if hasattr(tree, "batches"):
                    for lo, hi, frontier in tree.batches:
                        groups.append((k, self.part(s, k + 1, tree.group[lo:hi], c, lo, frontier)))
                else:
                    groups.append((k, self.part(s, k + 1, tree.group, c)))
            fw, own, terms, back, upd = trunk
            seq = fw + own + terms
            audit = [(fw + terms, back, 0)]
            # Opponent reach is dead after value reduction. Own reach may now reuse it.
            for k, (f, o, t, b, u) in groups:
                audit.append((f + t, b, k + 1))
                if hasattr(e, "training_group"):
                    seq.extend(e.training_group(self, s, k + 1, f, t, b, o, u))
                    continue
                seq.extend(f + t + b + o + u)
            for k, (_, gpu) in getattr(tree, "rivers", {}).items():
                _, _, sync, offsets = gpu[s]
                if sync and offsets:
                    seq.append(d.invocation(e.sync_turn, len(sync), len(offsets), self.reg[k+1],
                                            self.avg[k+1], e.upload(offsets.tobytes()),
                                            e.upload(sync.tobytes()), U(len(sync))))
            seq.extend(back + upd)
            if sharing:
                seq.append(sharing.sync_flop(self, s))
            self.train.extend(seq)
            self.frozen.append(audit)
        d.sync()
        check(
            d.bytes["owned"] <= tree.estimate,
            ("descriptor bound", d.bytes, tree.estimate),
        )
        self.peak = e.sample()
        self.stream = ScheduledStream()
        self.chunk = 1
        try:
            self.stream.capture(self.train, self.chunk)
            self.peak = max(self.peak, e.sample())
        except BaseException:
            self.stream.close()
            raise
        self.init = now() - self.start

    def part(self, s, g, nodes, c, offset=0, frontier=None):
        e, d, t = self.e, self.d, self.tree
        a, b = e.widths[s], e.widths[1 - s]
        val, opp, own = self.val, self.opp[1 - s], self.own[s]
        reg, avg = self.reg[g], self.avg[g]
        h, v = e.hand[s], e.hand[1 - s]
        pad = t.pad - offset if g else 0
        start = len(t.trunk) + t.pad if g else 0
        cards = [z for z in e.cards if z != c] if g else []
        ranks = [e.pair[tuple(sorted((c, r)))] for r in cards]
        # Encode the public chance factors once at each leaf, including early folds.
        denom = 45 if g else 1
        inv = d.invocation
        cache = self.shared
        pro = e.packed_propagate if g else e.propagate
        red = e.packed_reduce_level if g else e.reduce_level
        update = e.packed_update_cfr_plus if g else e.update_cfr_plus_counter
        me, them = self.lookup[g][s], self.lookup[g][1 - s]
        key = (bool(g), offset)
        if frontier is None:
            frontier = t.frontier
        fused = g and getattr(e, "fused_reach", False)
        if fused:
            from river_fast import routes, parent_row
            if key not in cache:
                cache["routes", key] = routes(t, nodes, start, pad, frontier, s)
            own_src, opp_src, needed, own_dst, reach_depth = cache["routes", key]
        if key not in cache:
            levels = {}
            edges, up, kids = [], [], []
            for i, n in enumerate(nodes, start):
                if n.kind not in "dc" or (n.kind == "c" and not g):
                    continue
                fw, ow, reduce, deal, collect = levels.setdefault(
                    n.depth, ([], [], [], [], [])
                )
                if n.kind == "c":
                    collect.extend([i, *[k + pad for r, k in n.edges], 0])
                    if not fused:
                        deal.extend((i, k + pad, r) for r, k in n.edges)
                    continue
                arity = len(n.edges)
                mine = n.seat == s
                slot = t.keys[i - pad] if g else 0
                reduce.extend([i * a, len(edges) // 2, arity, (slot + 1) * int(mine)])
                arity |= slot << 8
                if fused:
                    children = [j + pad for _, j in n.edges]
                    # Only the forward traversal uses the seat's dependency
                    # depth. Values still reduce in reverse public order.
                    fw, ow, _, _, _ = levels.setdefault(reach_depth[i], ([], [], [], [], []))
                    if mine:
                        parent_row(ow, own_src[i], children, slot, a, needed, own_dst)
                    else:
                        parent_row(fw, opp_src.get(i, i), children, slot, b, dest=opp_src)
                    for j in children:
                        edges.extend((j*a, own_src[i]*a if mine else 0))
                    continue
                if mine:
                    up.extend([i * a, len(kids), arity, n.offset])
                for k, (_, j) in enumerate(n.edges):
                    j += pad
                    index = k if g else n.offset + k * e.widths[n.seat]
                    edges.extend([j * a, index])
                    fw.extend(
                        [i * b, j * b, 0xFFFFFFFF if mine else index, n.offset, arity]
                    )
                    ow.extend(
                        [i * a, j * a, index if mine else 0xFFFFFFFF, n.offset, arity]
                    )
                    if mine:
                        kids.append(j * a)

            def block(z):
                return e.upload(ints(z)) if z else None

            layers = []
            for depth in sorted(levels):
                f, o, r, ch, re = levels[depth]
                layers.append(
                    (
                        block(f),
                        block(o),
                        block(r),
                        ch,
                        block(re),
                        (len(f)//13, len(o)//13) if fused else len(f) // 5,
                        len(r) // 4,
                        len(re) // 50,
                    )
                )
            cache[key] = (block(edges), block(up), block(kids), len(up) // 4, layers)
        edge, info, kids, count, layers = cache[key]
        fw, ow, bw, terms, upd = [], [], [], [], []

        def jobs(dest, fn, width, rows, desc, stride, make):
            for lo in range(0, rows, 60000):
                dest.append(
                    inv(
                        fn,
                        width,
                        min(60000, rows - lo),
                        *make(ptr(desc, lo * stride * 4)),
                    )
                )

        def chance(rows):
            if not rows:
                return
            desc = e.upload(ints(x for triple in rows for x in triple))
            jobs(
                fw, e.forward_cards, b, len(rows), desc, 3, lambda q: (opp, v, q, U(b))
            )
            jobs(
                ow, e.forward_cards, a, len(rows), desc, 3, lambda q: (own, h, q, U(a))
            )

        # G6 fused consumers resolve blockers at use. Their sources
        # already point to the preceding weighted action (see routes).
        if g and t.trunk and not fused:
            chance([(i, t.trunk[i].edges[0][1] + pad, c) for i, _, _ in frontier])
        for f, o, r, ch, re, ne, nr, nc in layers:
            rev = []
            if fused:
                jobs(fw, pro, b, ne[0], f, 13, lambda q: (opp, q, reg, U(b), U(1), *them))
                jobs(ow, pro, a, ne[1], o, 13, lambda q: (own, q, reg, U(a), U(1), *me))
            else:
                jobs(fw, pro, b, ne, f, 5, lambda q: (opp, q, reg, U(b), U(1), *them))
                jobs(ow, pro, a, ne, o, 5, lambda q: (own, q, reg, U(a), U(1), *me))
            if ch:
                chance([(i, j, cards[k]) for i, j, k in ch])
            jobs(
                rev,
                red,
                a,
                nr,
                r,
                4,
                lambda q: (val, Q(0), q, edge, reg, U(a), U(0), U(1), *me),
            )
            if (s, g) in self.river_maps:
                jobs(rev, e.collect_rivers, a, nc, re, 50,
                     lambda q: (val, q, U(a), self.river_maps[s, g]))
            else:
                jobs(rev, e.reduce_flop_cards, a, nc, re, 50,
                     lambda q: (val, q, U(a), U(0), U(48), U(0)))
            bw = rev + bw
        if g and t.trunk:
            # Same local slots per turn group. First group clears each flop frontier.
            if getattr(t, "sharing", None):
                bw.append(t.sharing.collect(self, s, g - 1, frontier, pad))
            else:
                rows = ints(
                    x
                    for i, _, _ in frontier
                    for x in [i] + [t.trunk[i].edges[0][1] + pad] * 49
                )
                bw.append(
                    inv(
                        e.reduce_flop_cards,
                        a,
                        len(frontier),
                        val,
                        e.upload(rows),
                        U(a),
                        U(g - 1),
                        U(1),
                        U(0),
                    )
                )
        if g and hasattr(e, "terminals"):
            terms.extend(e.terminals(self, s, nodes, start, c, key, opp_src if fused else {}))
            nodes = ()
        folds, shows = bytearray(), bytearray()
        for i, n in enumerate(nodes, start):
            if n.kind not in "fs":
                continue
            factor = denom * (44 if n.card >= 0 else 1)
            z = n.amount / factor
            if n.kind == "s":
                shows.extend(struct.pack("<IIf", i, ranks[n.card], z))
            else:
                dead = (1 << c if g else 0) | (1 << cards[n.card] if n.card >= 0 else 0)
                folds.extend(
                    struct.pack("<IIIfQ", i, 0, 0, -z if n.seat == s else z, dead)
                )
        if folds:
            jobs(
                terms,
                e.fold_block,
                64,
                len(folds) // 24,
                e.upload(bytes(folds)),
                6,
                lambda q: (val, opp, q, h, v, *e.fold_args[s], U(a), U(b)),
            )
        if shows:
            desc = e.upload(bytes(shows))
            terms.extend(
                e.showdown_jobs(s, val, opp, desc, len(shows) // 12, scratch=self.scratch)
            )
        jobs(
            upd,
            update,
            a,
            count,
            info,
            4,
            lambda q: (reg, avg, reg, val, own, q, kids, U(a), self.ctr, U(1), *me),
        )
        return fw, ow, terms, bw, upd

    def _advance(self, until):
        limit = round_limit(self.delay, self.e.dcfr)
        check(limit >= until > self.rounds, "rounds")
        while self.rounds < until:
            n = min(until - self.rounds, 2)
            t = now()
            self.stream.submit(self.train, n, self.chunk)
            self.train_s += now() - t
            self.rounds += n
            self.peak = max(self.peak, self.e.sample())
        (tick,) = self.d.read(self.ctr, 1)
        check(struct.unpack("<I", struct.pack("<f", tick))[0] == until - self.delay, "counter")

    def delay_average(self, delay):
        """Preserve regrets, reset both the linear weight clock and average.

        The two update kernels use the round counter only for average weight.
        No persistent policy or regret cells cross the PCIe bus at this boundary.
        """
        check(not self.e.dcfr and self.rounds == self.delay == 0 and 0 < delay <= MAX_ROUNDS, "delay")
        self._advance(delay)
        t = now()
        sizes = [self.tree.units[0]] + [x[0] for x in self.tree.infos]
        for p, n in zip(self.avg, sizes, strict=True):
            if n:
                call("cuMemsetD32_v2", [Q, U, Z], p, 0, n)
        call("cuMemsetD32_v2", [Q, U, Z], self.ctr, 0, 1)
        self.d.sync()
        self.delay = delay
        self.train_s += now() - t
        self.e.monitor.check()

    def run(self, until):
        samples = getattr(self.e.monitor, "stats", [])
        begin = len(samples)
        self._advance(until)
        split = len(samples)
        record = self.evaluate()
        for phase, rows in (("training", samples[begin:split]), ("evaluation", samples[split:])):
            if rows:
                record[phase + "LocalPeak"] = max(x[0] for x in rows)
        return record

    def _audit_jobs(self, s, best):
        """Read the current average banks. Only the addresses are invariant."""
        e, d = self.e, self.d
        a, b = e.widths[s], e.widths[1 - s]

        def prepare(jobs, g):
            for job in jobs:
                fn, _, count, args, _ = job
                if fn is e.propagate or fn is e.packed_propagate:
                    if g:
                        fn = e.packed_avg_propagate
                    job = d.invocation(fn, b, count, args[0], args[1], self.avg[g], *args[3:])
                elif fn is e.reduce_level or fn is e.packed_reduce_level:
                    if g:
                        fn = e.packed_avg_reduce_level
                    if best:
                        job = d.invocation(e.audit_br, a, count, self.val, args[2], args[3], U(a))
                    else:
                        job = d.invocation(fn, a, count, *args[:4], self.avg[g], *args[5:])
                yield job

        top, *groups = self.frozen[s]
        yield from prepare(top[0], 0)
        for forward, rev, g in groups:
            e.monitor.check()
            yield from prepare(forward, g)
            yield from prepare(rev, g)
        yield from prepare(top[1], 0)

    def _audit_pass(self, s, best):
        # A single final checkpoint never pays for four additional graphs.
        # Keep each readback as a synchronization boundary, as in training.
        if not self._repeat_audit:
            for job in self._audit_jobs(s, best):
                self.d.launch(job)
            return
        key = s, best
        self.e.monitor.check()
        if key not in self._audit_streams:
            jobs = list(self._audit_jobs(s, best))
            stream = ScheduledStream()
            self._audit_cleanup.callback(stream.close)
            stream.capture(jobs, 1)
            self._audit_streams[key] = stream
        self._audit_streams[key].submit((), 1, 1)
        self.e.monitor.check()

    def _can_reuse_audits(self):
        # CUDA owns the graph allocations, outside the quoted device banks.
        # Reserve extra headroom *after* the worker's runtime and desktop
        # margins. Near the limit or for unusually deep graphs, launch as before.
        return (type(self) is Solver and getattr(self.tree, "e6m9", False)
                and self.d.budget - self.tree.estimate >= 256 * MIB
                and len(self.train) <= 8192)

    def evaluate(self):
        e, d = self.e, self.d
        start = now()
        out = []
        for best in (False, True):
            root = []
            for s in (0, 1):
                self._audit_pass(s, best)
                z = e.pull(self.val, e.widths[s])
                root.append(
                    math.fsum(x * y for x, y in zip(z, self.w[s])) / self.joint / 100
                )
            out.append(root)
        (ev, ip), (br, ib) = out
        check(abs(ev + ip) < 0.0005 and min(br - ev, ib - ip) > -0.0005, f"EV/BR {out}")
        self._repeat_audit = self._can_reuse_audits()
        self.peak = max(self.peak, e.sample())
        return dict(
            nodes=self.tree.nodes,
            rounds=self.rounds,
            bb_ev=ev,
            sb_ev=ip,
            bb_br=br,
            sb_br=ib,
            half_pct=(br + ib) * 5000 / self.tree.trunk[0].amount,
            state_bytes=self.tree.state,
            arena_bytes=self.tree.workspace,
            owned=d.bytes["owned"],
            cuda_delta=self.peak,
            h2d=d.bytes["upload"],
            d2h=d.bytes["diagnostic_readback"],
            init_s=self.init,
            train_s=self.train_s,
            eval_s=now() - start,
            wall_s=now() - self.start,
        )

    def retain_averages(self):
        """End packed training permanently before allocating CPU Full buffers."""
        from e6m9 import words
        d, e = self.d, self.e
        check(self.tree.e6m9 and self.stream is not None, "packed training required")
        stream, self.stream = self.stream, None
        try:
            self._audit_cleanup.close()
        finally:
            stream.close()
        d.sync()
        keep = {p.value for p in self._average_bases}
        sizes = [self.tree.units[0], *(words(n) for n, *_ in self.tree.infos)]
        check(len({p.value for p in self.avg}) == len(sizes), "missing policy bank")
        owned = e.static["owned"] + 4*sum(sizes)
        # Update the residency floor before freeing, so concurrent PDH
        # samples continue enforcing the entire remaining allocation.
        e.monitor.owned = owned
        for i in reversed(range(e.base, len(d.buffers))):
            if d.buffers[i].value not in keep:
                call("cuMemFree_v2", [Q], d.buffers[i])
                del d.buffers[i]
        check(keep == {p.value for p in d.buffers[e.base:]}, "unexpected export buffers")
        d.bytes["owned"] = owned
        e.sample()

    def close(self):
        try:
            self._audit_cleanup.close()
        finally:
            try:
                if self.stream:
                    self.stream.close()
            finally:
                self.e.free()
