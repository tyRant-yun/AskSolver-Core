"""Audit the realization weights themselves, before normalizing the archive."""

from math import fsum
from time import perf_counter
import numpy as np

from spot import check
from audit import bank_sizes
from evaluate import top_policy, flop_reach
from game import DCFR, joint
from reader import metadata


def inspect(fp, g, t, summary, full=True):
    check(summary["algorithm"] == DCFR, "this audit requires quadratic DCFR")
    count = summary["gpu"]["rounds"]
    total = fsum((k / count) ** 2 for k in range(1, count + 1))
    sizes = bank_sizes(t)
    fp.seek(0)
    trunk = np.fromfile(fp, "<f4", count=sizes[0])
    probs = top_policy(t, trunk)
    reach = flop_reach(t, g.weights, probs)
    mass = joint(g.masks, g.weights)
    ip = dict(t.trunk[0].edges)[0]
    nodes, rows, error = [0] * 3, [0] * 3, [0.0] * 3
    records, fronts = [], {}
    legal = [np.array(x, dtype=np.uint64) for x in g.masks]

    def decision(n, q, prior, st, live):
        x = q.reshape(len(n.edges), -1)
        expected = prior[n.seat][live[n.seat]]
        delta = np.abs(x.sum(axis=0, dtype=np.float64) - expected)
        check(
            x.shape[1] == len(expected) and np.isfinite(delta).all(),
            "invalid live pitch",
        )
        nodes[st] += 1
        rows[st] += len(expected)
        error[st] = max(error[st], float(delta.max(initial=0)))
        return x

    def visit(i, prior):
        n = t.trunk[i]
        if n.kind == "c":
            fronts[i] = prior
            return
        if n.kind != "d":
            return
        length = len(n.edges) * g.widths[n.seat]
        own = decision(
            n, trunk[n.offset : n.offset + length], prior, 0, [slice(None)] * 2
        )
        p = joint(g.masks, reach[i]) / mass
        children = [joint(g.masks, reach[j]) / mass for _, j in n.edges]
        check(abs(fsum(children) - p) < 1e-9, "normalized flop reach leak")
        records.append(
            dict(
                node=i,
                seat=n.seat,
                actions=[a for a, _ in n.edges],
                probability=p,
                children=children,
                mean_expected=float(np.mean(prior[n.seat], dtype=float)),
                mean_actual=float(own.sum(dtype=float) / own.shape[1]),
            )
        )
        for (_, j), r in zip(n.edges, own, strict=True):
            nxt = prior.copy()
            nxt[n.seat] = r
            visit(j, nxt)

    visit(0, [np.full(w, total) for w in g.widths])
    # Every turn and one preselected legal river per turn on deep jobs.
    # Remove blockers directly from physical masks, not via packed inverse maps.
    for k, c in enumerate(g.cards):
        if not full and k != 0:
            break
        part = np.fromfile(fp, "<f4", count=sizes[k + 1])
        _, _, indices, _ = t.infos[k]
        ordinal = (11 * k + 5) % 48
        r = [card for card in g.cards if card != c][ordinal]
        turn = [np.flatnonzero((a & (1 << c)) == 0) for a in legal]
        river = [np.flatnonzero((a & ((1 << c) | (1 << r))) == 0) for a in legal]

        def walk(i, prior):
            n = t.group[i - t.ntrunk]
            if n.kind == "c":
                return walk(n.edges[ordinal][1], prior)
            if n.kind != "d":
                return
            st = 1 if n.card < 0 else 2
            live = turn if st == 1 else river
            slot = t.keys[i]
            off, packed = indices[n.seat][2 * slot : 2 * slot + 2]
            card, pitch = divmod(packed, 65536)
            check(
                pitch == len(live[n.seat]) and card == n.card + 1,
                "map/physical disagreement",
            )
            if pitch == 0:
                return
            x = decision(n, part[off : off + pitch * len(n.edges)], prior, st, live)
            for (_, j), v in zip(n.edges, x, strict=True):
                nxt = prior.copy()
                a = np.zeros(g.widths[n.seat])
                a[live[n.seat]] = v
                nxt[n.seat] = a
                walk(j, nxt)

        for i, prev in fronts.items():
            walk(t.trunk[i].edges[0][1], prev)
    check(rows[0] and rows[1] and rows[2], "missing street")
    residual = max(error) / total
    return dict(
        rounds=count,
        dcfr_weight=total,
        nodes=nodes,
        hand_rows=rows,
        turn_banks=49 if full else 1,
        river_samples_per_turn=1,
        max_abs=error,
        max_relative=residual,
        passed=residual < 0.00003,
        ip_node=ip,
        flop=records,
    )


def checked(summary, full):
    def observe(fp, expected):
        start = perf_counter()
        g, t, s = metadata(fp, expected)
        summary.update(inspect(fp, g, t, s, full))
        summary["seconds_with_rehash"] = perf_counter() - start
        return g, t, s

    return observe
