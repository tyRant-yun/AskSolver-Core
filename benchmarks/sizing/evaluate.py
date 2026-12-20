"""Stream an authenticated RLP. Recompute EV, BR and optional all-menu responses."""

from concurrent.futures import ThreadPoolExecutor
import ctypes as C
from time import perf_counter as now

import numpy as np

from menus import ALL, OPTIONS, SEATS, check, digest, key, local_labels
from compile import DLL, SRC, STAMP
from audit import Ranks, bank_sizes
from game import compatible, joint
from reader import metadata


def resident(row):
    m, g = row["memory"], row["gpu"]
    check(
        row["contextVerified"]
        and row["policyValidated"]
        and 0 < g["owned"] <= row["estimatedGpuBufferBytes"]
        and m["resident_samples"] > 0
        and m["local_floor"] >= g["owned"]
        and m["nonlocal_peak"] <= m["nonlocal_base"]
        and m["peak_temp"] < 83
        and m["local_peak"] <= row["limitBytes"]
        and m["peak_increase"] < row["limitBytes"]
        and m["open_free"] - m["peak_increase"] > row["reserveBytes"],
        "residency failed",
    )


def legal_bits(g, t, scan):
    labels = local_labels(g, scan)
    result = {}

    def visit(i, street, high=0, last=g.minimum, raised=False):
        n = t.trunk[i] if street == 0 else t.group[i - t.ntrunk]
        if n.kind == "c":
            for _, j in n.edges:
                visit(j, street + 1)
            return
        if n.kind != "d":
            return
        p = n.amount
        masks = labels(street, n.seat, p, high, last, raised)
        check(
            [a for a, _ in n.edges if a > 0] == [a for a in masks if a > 0],
            "missing or spurious actions",
        )
        result[i] = [masks[a] for a, _ in n.edges]
        for a, j in n.edges:
            if a <= 0:
                visit(j, street)
            else:
                visit(j, street, a, a - high, bool(high and a < g.cap(p)))

    visit(0, 0)
    return result


def top_policy(t, raw):
    policies = {}
    for i, n in enumerate(t.trunk):
        if n.kind != "d":
            continue
        k, d = len(n.edges), t.widths[n.seat]
        q = raw[n.offset : n.offset + k * d].reshape((k, d)).astype(float)
        check(np.all(np.isfinite(q) & (q >= 0)), "invalid flop strategy")
        total = q.sum(axis=0)
        policies[i] = np.divide(q, total, out=np.full_like(q, 1 / k), where=total > 0)
    return policies


def flop_reach(t, weights, policies):
    reach = {0: [np.array(w, dtype=float) for w in weights]}
    for i, node in enumerate(t.trunk):
        if node.kind == "d":
            for (_, j), q in zip(node.edges, policies[i], strict=True):
                w = reach[i].copy()
                w[node.seat] = w[node.seat] * q
                reach[j] = w
    return reach


def u32(rows):
    return np.ascontiguousarray(rows, dtype=np.int32)


def pointers(*arrays):
    return [a.ctypes.data for a in arrays]


class Bank:
    """Preorder public templates. Compact pitch is recomputed from card masks in C++."""

    def __init__(self, g, t, flags, reach, counts, direct):
        check(STAMP.read_text().split() == [digest(SRC), digest(DLL)], "run compile.py")
        self.lib = C.CDLL(str(DLL))
        self.lib.bank.argtypes = [C.c_int] * 8 + [C.c_void_p] * 15
        self.lib.bank.restype = C.c_int
        self.g, self.t = g, t
        self.counts, self.direct = counts, direct
        self.ranks = Ranks(g)
        self.masks = [np.array(ms, dtype=np.uint64) for ms in g.masks]
        self.scores = [np.frombuffer(s, dtype=np.uint32) for s in self.ranks.ranks]
        nodes, edges = [], []
        for i, n in enumerate(t.group, t.ntrunk):
            kind = {"d": 0, "f": -1, "s": -2, "c": -3}[n.kind]
            nodes.append(
                (kind, n.seat, n.card + 1, int(2 * n.amount), len(edges), len(n.edges))
            )
            for a, (_, j) in enumerate(n.edges):
                edges.append((j - t.ntrunk, flags[i][a] if kind == 0 else 0))
        self.nodes, self.edges = u32(nodes), u32(edges)
        self.front = [i for i, _, _ in t.frontier]
        self.starts = u32([t.trunk[i].edges[0][1] - t.ntrunk for i in self.front])
        self.w = [np.array([reach[i][s] for i in self.front]) for s in range(2)]

    def __call__(self, c, raw):
        a, b = self.t.widths
        _, t, r = self.counts
        nf = len(self.front)
        cards = [k for k in self.g.cards if k != c]
        pair = u32([self.ranks.pair[tuple(sorted((c, k)))] for k in cards])
        dead = np.array(
            [1 << c] + [(1 << c) | (1 << k) for k in cards], dtype=np.uint64
        )
        values = [np.empty((nf, 1 + t * r, h), dtype=float) for h in (a, b)]
        stats = np.zeros((2, t + r), dtype=float)
        args = [
            self.nodes,
            self.edges,
            self.starts,
            *self.masks,
            dead,
            *self.scores,
            pair,
            raw,
            *self.w,
            *values,
            stats,
        ]
        check(
            raw.dtype == np.float32 and all(x.flags.c_contiguous for x in args),
            "bank strides",
        )
        status = self.lib.bank(
            a,
            b,
            t,
            r,
            len(self.nodes),
            raw.size,
            nf,
            int(self.direct),
            *pointers(*args),
        )
        check(status == 0, "FP64 response failure")
        return values, stats


def combine(bank, fp, sizes, workers, swap=None):
    """Bounded ordered reduction. No 49-bank memory mapping or disk-backed training."""
    check(1 <= workers <= 12, "expected 1–12 audit threads")
    total = stats = None
    pending = []
    with ThreadPoolExecutor(workers) as pool:
        for k in range(49 + workers - 1):
            if k < 49:
                raw = np.fromfile(fp, dtype="<f4", count=sizes[k + 1])
                check(raw.size == sizes[k + 1], "short turn bank")
                if swap is not None:
                    swap(k + 1, raw)
                pending.append(pool.submit(bank, bank.g.cards[k], raw))
                del raw
            if k >= workers - 1:
                part, cost = pending.pop(0).result()
                if total is None:
                    total, stats = part, cost
                else:
                    for x, y in zip(total, part, strict=True):
                        x += y
                    stats += cost
                del part, cost
    for x in total:
        x /= 45.0
    return total, stats / 45.0


def fold(g, node, reach, s):
    legal = np.array(compatible(g.masks[s], g.masks[1 - s], reach[1 - s]))
    return legal * node.amount * (-1 if node.seat == s else 1)


def flop_response(
    s, g, t, policies, reach, flags, counts, frontier, total, scale, scan
):
    f, a, b = counts
    h = g.widths[s]
    cond = {i: x for i, x in zip(frontier, total, strict=True)}
    local = np.zeros(f)
    examples = []
    root = 0 if s == 0 else t.trunk[0].edges[0][1]
    bit = 1 << np.arange(f)

    # Each row is a *single* menu across all occurrences of a street and across
    # deals. Take maxima over legal actions within a hand, never over menus.
    def visit(i):
        n = t.trunk[i]
        if n.kind == "f":
            ev = fold(g, n, reach[i], s)
            return ev, ev[None, None, :]
        if n.kind == "c":
            return cond[i][0], cond[i][None, 1:, :]
        ev = np.zeros(h)
        mine = s == n.seat
        br = np.full((f, a * b, h), -np.inf if mine else 0.0)
        qs = []
        for j, (_, child) in enumerate(n.edges):
            x, y = visit(child)
            if mine:
                ev += x * policies[i][j]
                allowed = (flags[i][j] & bit) != 0
                np.maximum(br, y, out=br, where=allowed[:, None, None])
                qs.append(x)
            else:
                ev += x
                br += y
        if mine and scan:
            q = np.stack(qs)
            top = q.max(axis=0)
            for j in range(f):
                keep = [k for k, x in enumerate(flags[i]) if x & (1 << j)]
                local[j] += np.dot(reach[i][s], top - q[keep].max(axis=0))
            if i == root and n.edges[0][0] == 0:
                examples.extend(opening_stats(g, n, policies[i], reach[i], q, scale))
        return ev, br

    ev, br = visit(0)
    check(np.all(np.isfinite(br)), "empty best response")
    w = np.asarray(g.weights[s])
    return (
        float(np.dot(ev, w) / scale),
        (br.reshape(-1, h) @ w) / scale,
        local / scale,
        examples,
    )


def opening_stats(g, n, policy, reach, q, scale):
    """Reached masses and one-step loss: check and all legal siblings included."""
    s = n.seat
    compat = np.array(compatible(g.masks[s], g.masks[1 - s], reach[1 - s]))
    joint_mass = reach[s] * compat
    mass = joint_mass.sum()
    if not mass:
        return []
    used = policy * joint_mass
    rows = []
    for k, (a, _) in enumerate(n.edges):
        weight = used[k].sum()
        alt = np.delete(q, k, axis=0)
        if not len(alt):
            continue
        cost = np.maximum(0.0, q[k] - alt.max(axis=0))
        row = dict(
            seat=SEATS[s],
            toCbb=a,
            rootReach=100 * mass / scale,
            frequencyPct=100 * weight / mass,
            dropFrozenBB=np.dot(reach[s], cost) / scale,
            strictBestMassPct=100 * joint_mass[cost > 1e-7].sum() / mass,
            tv={},
            compositionPct={},
        )
        if weight > 0:
            distribution = used[k] / weight
            for j, (other, _) in enumerate(n.edges):
                other_mass = used[j].sum()
                if j != k and other_mass > 0:
                    row["tv"][str(other)] = (
                        abs(distribution - used[j] / other_mass).sum() / 2
                    )
            for i, hand in enumerate(g.hands[s]):
                c = bucket(g, hand)
                by = row["compositionPct"]
                by[c] = by.get(c, 0.0) + 100 * distribution[i]
        rows.append(row)
    return rows


def bucket(g, hand):
    """Readable, exclusive flop rank groups. Draws and kickers are not classified."""
    board = [x // 4 for x in g.board]
    ranks = ["23456789TJQKA".index(hand[i]) for i in (0, 2)]
    if ranks[0] == ranks[1]:
        if ranks[0] in board:
            return "pocketHit"
        return "overpair" if ranks[0] > max(board) else "otherPocket"
    hits = sum(x in board for x in ranks)
    if hits == 2:
        return "bothHit"
    if hits == 1:
        return "topHit" if max(board) in ranks else "lowerHit"
    return "twoOver" if min(ranks) > max(board) else "otherUnpaired"


def evaluate(path, expected, scan=False, workers=4, direct=False, overlay=None, *, read_metadata=None):
    if read_metadata is None:
        read_metadata = metadata
    start = now()
    with path.open("rb") as fp:
        g, t, summary = read_metadata(fp, expected)
        resident(summary)
        check(not direct or max(g.widths) <= 12, "direct audit is a tiny-game test")
        counts = list(map(len, OPTIONS)) if scan else [1, 1, 1]
        flags = legal_bits(g, t, scan)
        sizes = bank_sizes(t)
        fp.seek(0)
        top = np.fromfile(fp, "<f4", count=sizes[0])
        if overlay is not None:
            overlay.bind(g, t)
            overlay(0, top)
        policies = top_policy(t, top)
        reach = flop_reach(t, g.weights, policies)
        bank = Bank(g, t, flags, reach, counts, direct)
        prep = now()
        values, costs = combine(bank, fp, sizes, workers, overlay)
        check(fp.tell() == t.state // 2, "archive size")
    scale = 100 * joint(g.masks, g.weights)
    evs, brs, screens, opening = [], [], [], []
    for s in range(2):
        ev, response, flop_cost, rows = flop_response(
            s, g, t, policies, reach, flags, counts, bank.front, values[s], scale, scan
        )
        evs.append(ev)
        brs.append(float(response[-1]))
        opening.extend(rows)
        if scan:
            check(
                len(response) == len(ALL) and response.max() <= response[-1] + 1e-9,
                "full menu dominance",
            )
            local = [
                flop_cost,
                costs[s, : counts[1]] / scale,
                costs[s, counts[1] :] / scale,
            ]
            for i, m in enumerate(ALL):
                single = [
                    v[opts.index(pair)] for v, opts, pair in zip(local, OPTIONS, m)
                ]
                screens.append(
                    dict(
                        seat=SEATS[s],
                        menu=key(m),
                        br_bb=response[i],
                        frozen_loss_bb=response[-1] - response[i],
                        flop_step_bb=single[0],
                        turn_step_bb=single[1],
                        river_step_bb=single[2],
                    )
                )
    record = summary["gpu"]
    got = dict(bb_ev=evs[0], sb_ev=evs[1], bb_br=brs[0], sb_br=brs[1])
    check(
        abs(sum(evs)) < 1e-7 and min(b - e for b, e in zip(brs, evs)) >= -1e-8,
        "EV/BR identity",
    )
    delta = None
    if overlay is None:
        delta = max(abs(v - record[k]) for k, v in got.items())
        check(delta < 0.0002, ("GPU/FP64 discrepancy", delta))
    got.update(
        half_pct=sum(brs) * 5000 / g.pot,
        gpu_max_delta=delta,
        zero_sum=abs(sum(evs)),
        archive_bytes=summary["archiveBytes"],
        audit_s=now() - start,
        prepare_s=prep - start,
        threads=workers,
        direct=direct,
        opening=opening,
    )
    return got, screens
