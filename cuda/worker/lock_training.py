"""Resident equilibrium solve with a sparse constraint bank and separate BR passes."""

from collections import Counter, defaultdict
from ctypes import c_double
from math import fsum
from time import perf_counter

from driver import F, Q, U
from game import HERE, check
from training import Solver, ptr


def metrics(ev, best, pot):
    gain = [b - v for b, v in zip(best, ev, strict=True)]
    check(min(gain) >= -0.0005, "negative BR gain outside tolerance")
    half = fsum(gain) / 2.
    return dict(evBb=ev, brBb=best, gainBb=gain, halfNashConvBb=half,
                halfNashConvPctPot=10000 * half / pot)


class LockedSolver(Solver):
    def __init__(self, engine, tree, weights, rules):
        self.constraints = defaultdict(list)
        for rule in rules.values():
            decision = rule.decision
            self.constraints[decision.node.seat, decision.group].append(rule)
        module = engine.d.module(HERE / "nodelock.ptx")
        self.update = engine.d.function(module, "update")
        self.best = engine.d.function(module, "restricted")
        self.finish = []
        self.after = {}
        super().__init__(engine, tree, weights)

    def part(self, s, group, nodes, card):
        fw, ow, terms, back, update = super().part(s, group, nodes, card)
        rules = self.constraints.get((s, group))
        if not rules:
            return fw, ow, terms, back, update

        d, e, tree = self.d, self.e, self.tree
        pad = tree.pad if group else 0
        width = e.widths[s]
        patches = defaultdict(list)
        for rule in rules:
            dec = rule.decision
            n, k = len(rule.rows), len(dec.node.edges)
            base, pitch, inverse = rule.addresses(tree)
            check(all(inverse[i] < pitch for i in rule.rows), "blocked live index")
            hands = d.upload(U, [x for i in rule.rows for x in (i, inverse[i])])
            children = d.upload(U, [(index + pad) * width for _, index in dec.node.edges])
            fixed = d.upload(F, [p for row in rule.rows.values() for p in row])
            regret = d.zeros(n*k)
            extra = Q(0)
            if rule.mass is not None:
                # Fixed own reach includes physical range weights, unlike the
                # resident averaging arena, which starts at 1 for every hand.
                extra = d.upload(c_double, [dec.reach[s][i] for i in rule.rows]
                                 + [rule.mass[i] for i in rule.rows]
                                 + [rule.frequency]*n + [0.]*(n + 1))
            target, frequency = U(rule.target), c_double(rule.frequency)
            args = (ptr(self.reg[group], 4*base), ptr(self.avg[group], 4*base),
                    self.val, self.ctr, children, hands, fixed, regret, extra, U(n), U(k),
                    U(pitch), target, frequency, U(e.dcfr))
            # Aggregate projection coordinates all hands in a single block.
            lanes = 64 if rule.mass is not None else n
            step = d.invocation(self.update, lanes, 1, *args, U(0))
            d.launch(step)  # counter=0 seeds the feasible first policy
            update.append(step)
            self.finish.append(d.invocation(self.update, lanes, 1, *args, U(1)))
            patches[dec.node.depth].append(
                d.invocation(self.best, n, 1, self.val, children, hands, fixed, extra,
                             U(n), U(k), U((dec.index + pad)*width), target, frequency)
            )

        # Solver.part batches reductions by decreasing depth and chunks large
        # levels. Attach the sparse BR override after the last chunk, before
        # the parent reduction, never to the training graph or unlocked BR.
        remaining = Counter(node.depth for node in nodes if node.kind == "d")
        depths = sorted(remaining)
        for job in back:
            if job[0] is e.reduce_level or job[0] is e.packed_reduce_level:
                depth = depths[-1]
                remaining[depth] -= job[2]
                check(remaining[depth] >= 0, "unexpected reduction schedule")
                if not remaining[depth]:
                    depths.pop()
                    if depth in patches:
                        self.after[id(job)] = patches.pop(depth)
        check(not depths and not patches, "missing BR layer")
        return fw, ow, terms, back, update

    def restricted_value(self, s):
        d, e = self.d, self.e
        width = e.widths[s]

        def launch(jobs, group):
            for job in jobs:
                fn, _, count, args, _ = job
                if fn is e.propagate or fn is e.packed_propagate:
                    propagate = e.packed_avg_propagate if group else e.propagate
                    d.launch(d.invocation(propagate, e.widths[1-s], count, args[0],
                                          args[1], self.avg[group], *args[3:]))
                elif fn is e.reduce_level or fn is e.packed_reduce_level:
                    d.launch(d.invocation(e.audit_br, width, count, self.val, args[2],
                                          args[3], U(width)))
                    for patch in self.after.get(id(job), ()):
                        d.launch(patch)
                else:
                    d.launch(job)

        top, *groups = self.frozen[s]
        launch(top[0], 0)
        for forward, reverse, group in groups:
            e.monitor.check()
            launch(forward, group)
            launch(reverse, group)
        launch(top[1], 0)
        root = e.pull(self.val, width)
        return fsum(v*w for v, w in zip(root, self.w[s], strict=True)) / self.joint / 100

    def evaluate(self):
        # This is the sole final checkpoint. finish changes the scale of rows,
        # so continuing to average after it would give incorrect weights.
        start = perf_counter()
        for job in self.finish:
            self.d.launch(job)
        result = super().evaluate()
        ev = [result["bb_ev"], result["sb_ev"]]
        best = [result["bb_br"], result["sb_br"]]
        constrained = best.copy()
        for seat in sorted({s for s, _ in self.constraints}):
            constrained[seat] = self.restricted_value(seat)
            check(constrained[seat] <= best[seat] + .0005, "restricted BR exceeds unlocked BR")
        self.restricted = metrics(ev, constrained, self.tree.trunk[0].amount)
        self.unlocked = metrics(ev, best, self.tree.trunk[0].amount)
        self.peak = max(self.peak, self.e.sample())
        result.update(cuda_delta=self.peak, d2h=self.d.bytes["diagnostic_readback"],
                      eval_s=perf_counter() - start, wall_s=perf_counter() - self.start)
        return result
