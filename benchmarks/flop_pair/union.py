"""Exact, read-only, common-game policy evaluation. No regret/training state."""

from time import perf_counter as now
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import numpy as np

from measure import ARMS, PIN, safe_home, settings
from spot import (
    CAP,
    DEV,
    HOLDOUT,
    check,
    describe,
    digest,
    game,
    profile,
    read,
    reference,
)
from menus import build_input, write
from audit import bank_sizes
from evaluate import (
    Bank,
    flop_reach,
    flop_response,
    fold,
    legal_bits,
    resident,
    top_policy,
)
from game import compatible, joint
from reader import metadata
from runner import Rejected, worker


def opened(stack, folder, spot):
    result = read(folder / "result.json")
    fp = stack.enter_context((folder / "policy.rlp").open("rb"))
    g, t, r = metadata(fp, result["manifest"])
    resident(r)
    check(
        g.spec == build_input(spot, profile(result["pair"]))
        and digest(folder / "input.json") == result["input"] == r["inputSha256"]
        and r["buildSha256"] == result["build"]
        and r["gpu"]["rounds"] == 640
        and r["limitBytes"] == CAP
        and read(folder / "flow.json")["passed"],
        "incompatible or incomplete finalist",
    )
    fp.seek(0)
    return fp, t, result


def widen(raw, source, src_node, dst_node, width):
    """Copy old raw sums by amount. Empty rows stay uniform on OLD actions only."""
    required = list(dict(dst_node.edges))
    actions = list(dict(src_node.edges))
    check(
        actions[0] == required[0] == 0 and set(actions) <= set(required),
        "opening not nested",
    )
    low = src_node.offset
    src = source[low : low + width * len(actions)].reshape(len(actions), width)
    check(np.isfinite(src).all() and np.all(src >= 0), "invalid IP policy")
    high = dst_node.offset
    dst = raw[high : high + width * len(required)].reshape(len(required), width)
    dst[:] = 0
    empty = src.sum(axis=0, dtype=np.float64) == 0
    for i, a in enumerate(actions):
        j = required.index(a)
        dst[j] = src[i]
        dst[j, empty] = 1
    expected = src.astype(float)
    expected[:, empty] = 1
    expected /= expected.sum(axis=0)
    actual = dst.astype(float)
    actual /= actual.sum(axis=0)
    check(
        np.array_equal(actual[[required.index(a) for a in actions]], expected)
        and not any(dst[i].any() for i, a in enumerate(required) if a not in actions),
        "new action mass",
    )


class Mapping:
    """Visit histories by action amount, kind, seat and deal, never child position.

    Each IP copies its own policy up to a missing bet. BB always takes the
    first available donor (fixed, locked, adaptive). Both seats inherit that
    donor below an unreachable bet for which the target IP has no history.
    """

    def __init__(self, union, trees, ip):
        self.t = union
        self.sources = trees
        self.ip = ip
        self.top = []
        self.rows = []
        nodes = union.trunk + union.group
        donors = [s.trunk + s.group for s in trees]
        self.price_node = dict(union.trunk[0].edges)[0]
        self.price_src = dict(trees[ip].trunk[0].edges)[0]

        def link(i, indices):
            n = nodes[i]
            check(bool(indices), "uncovered union history")
            actor = ip if n.seat == 1 and ip in indices else min(indices)
            j = indices[actor]
            origin = trees[actor]
            src = donors[actor][j]
            children = {}
            for k, ix in indices.items():
                s = donors[k][ix]
                check(
                    (n.kind, n.seat, n.amount, n.card, n.depth)
                    == (s.kind, s.seat, s.amount, s.card, s.depth),
                    "incompatible history",
                )
                if i != self.price_node:
                    check(
                        [a for a, _ in n.edges] == [a for a, _ in s.edges],
                        "opponent rule or continuation changed",
                    )
                children[k] = dict(s.edges)
            if n.kind == "d" and i != self.price_node:
                if i < union.ntrunk:
                    self.top.append(
                        (
                            actor,
                            n.offset,
                            src.offset,
                            len(n.edges) * union.widths[n.seat],
                        )
                    )
                else:
                    self.rows.append(
                        (actor, n.seat, union.keys[i], origin.keys[j], len(n.edges))
                    )
            for a, child in n.edges:
                nxt = {k: d[a] for k, d in children.items() if a in d}
                link(child, nxt)

        link(0, dict.fromkeys(range(len(trees)), 0))
        check(len(self.rows) == sum(union.slots), "incomplete group mapping")

    def pack(self, k, donors, count):
        dst = np.empty(count, dtype="<f4")
        copied = 0
        if not k:
            for donor, off, src, n in self.top:
                dst[off : off + n] = donors[donor][src : src + n]
                copied += n
            node = self.t.trunk[self.price_node]
            width = self.t.widths[1]
            widen(
                dst,
                donors[self.ip],
                self.sources[self.ip].trunk[self.price_src],
                node,
                width,
            )
            copied += len(node.edges) * width
        else:
            out = self.t.infos[k - 1][2]
            sources = [t.infos[k - 1][2] for t in self.sources]
            for donor, seat, x, y, arity in self.rows:
                a = out[seat]
                b = sources[donor][seat]
                off, p = a[2 * x], a[2 * x + 1]
                src, q = b[2 * y], b[2 * y + 1]
                check(p == q, "card/pitch changed")
                n = arity * (p & 65535)
                dst[off : off + n] = donors[donor][src : src + n]
                copied += n
        check(copied == count, "wrong bank coverage")
        return dst


def backup(g, t, reach, bank, values):
    """Per-IP-hand continuation BR after BB checks, with BB reach already inside."""
    frontier = dict(zip(bank.front, values[1], strict=True))

    def visit(i):
        n = t.trunk[i]
        if n.kind == "c":
            return frontier[i][1]
        if n.kind == "f":
            return fold(g, n, reach[i], 1)
        children = np.stack([visit(j) for _, j in n.edges])
        return children.max(axis=0) if n.seat == 1 else children.sum(axis=0)

    root = t.trunk[0]
    idx = dict(root.edges)[0]
    ip = t.trunk[idx]
    q = {a: visit(j) for a, j in ip.edges}
    lead = sum(visit(j) for a, j in root.edges if a)
    return q, lead


def diagnostics(g, reach, prices, pol, q, lead, scale):
    """Pivotal value in bb per original deal vs one fixed BB, not deletion/retraining."""
    w = np.asarray(g.weights[1])
    m = w * np.asarray(compatible(g.masks[1], g.masks[0], reach[0]))
    mass = m.sum()
    check(mass > 0, "unreached check")

    def value(v):
        return float(v @ w / scale)

    def best(options):
        return np.maximum.reduce([q[a] for a in options])

    options = [0, *prices]
    mx = best(options)
    union = best(list(q))
    actions = []
    for a in options:
        alt = best([b for b in options if b != a])
        probability = pol[list(q).index(a)]
        actions.append(
            dict(
                cbb=a,
                frequency_pct=float(100 * (m @ probability) / mass),
                strict_best_pct=float(100 * m[q[a] > alt + 1e-7].sum() / mass),
                unique_bb=value(mx - alt),
            )
        )
    # Total variation of the actual betting-hand distributions, conditional
    # on the common BB check. It describes composition, never search rank.
    masses = [m * pol[list(q).index(a)] for a in prices]
    tv = None
    if all(x.sum() > 0 for x in masses):
        left, right = [x / x.sum() for x in masses]
        tv = float(0.5 * np.abs(left - right).sum())
    extra = [
        dict(cbb=a, gain_bb=value(np.maximum(q[a] - mx, 0)))
        for a in q
        if a not in options
    ]
    return dict(
        check_mass=float(100 * mass / scale),
        actions=actions,
        mix_tv=tv,
        extra=extra,
        pair_br=value(lead + mx),
        all_br=value(lead + union),
        missing_bb=value(union - mx),
    )


def evaluate_common(g, t, streams, trees, pairs, workers=4, direct=False):
    """Stream all 49 banks into the independent FP64 judge. Deal normalization 45 x 44."""
    check(len(pairs) == len(streams) == len(trees), "unpaired donor")
    mapping = [Mapping(t, trees, i) for i in range(len(trees))]
    sizes = [bank_sizes(s) for s in trees]
    target = bank_sizes(t)

    def take(k):
        donors = [
            np.fromfile(f, "<f4", count=z[k])
            for f, z in zip(streams, sizes, strict=True)
        ]
        check(
            all(len(d) == z[k] for z, d in zip(sizes, donors, strict=True)),
            "short donor",
        )
        return donors

    flags = legal_bits(g, t, False)
    counts = (1, 1, 1)
    top = take(0)
    policies = [top_policy(t, m.pack(0, top, target[0])) for m in mapping]
    reaches = [flop_reach(t, g.weights, p) for p in policies]
    banks = [Bank(g, t, flags, r, counts, direct) for r in reaches]
    values = [None] * len(banks)
    pending = []

    def collect():
        j, f = pending.pop(0)
        x, _ = f.result()
        if values[j] is None:
            values[j] = x
        else:
            for a, b in zip(values[j], x, strict=True):
                a += b

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k, c in enumerate(g.cards, 1):
            parts = take(k)
            for j, m in enumerate(mapping):
                pending.append(
                    (j, pool.submit(banks[j], c, m.pack(k, parts, target[k])))
                )
                if len(pending) >= workers:
                    collect()
            del parts
        while pending:
            collect()
    for f, s in zip(streams, trees, strict=True):
        check(f.tell() == s.state // 2, "donor bytes")
    result = []
    same = None
    scale = 100 * joint(g.masks, g.weights)
    for i, (v, p, w, bank) in enumerate(
        zip(values, policies, reaches, banks, strict=True)
    ):
        for a in v:
            a /= 45.0
        ev, br = [], []
        for seat in range(2):
            x, y, _, _ = flop_response(
                seat, g, t, p, w, flags, counts, bank.front, v[seat], scale, False
            )
            ev.append(float(x))
            br.append(float(y[0]))
        check(
            abs(sum(ev)) < 1e-7 and min(a - b for a, b in zip(br, ev)) > -1e-8,
            "joint EV/BR",
        )
        q, lead = backup(g, t, w, bank, v)
        cf = np.stack([lead, *q.values()])
        if same is None:
            same = cf
        check(np.max(np.abs(same - cf)) < 1e-7, "BB is not common to all strategies")
        ix = mapping[i].price_node
        extra = diagnostics(g, w[ix], pairs[i], p[ix], q, lead, scale)
        check(abs(extra["all_br"] - br[1]) < 1e-9, "opening backup mismatch")
        result.append(
            dict(
                pair=pairs[i],
                sb_ev=ev[1],
                bb_ev=ev[0],
                bb_br=br[0],
                sb_br=br[1],
                ip_gain=br[1] - ev[1],
                bb_gain=br[0] - ev[0],
                half_pct=sum(br) * 5000 / g.pot,
                lower=-br[0],
                upper=br[1],
                options=extra,
            )
        )
    return result


def run(base, source, board, start):
    cfg = settings()
    home = base / board
    out = home / "common"
    out.mkdir(exist_ok=False)
    spot, _ = reference(source, board)
    inputs = [home / k / "final" for k in ARMS]
    with ExitStack() as stack:
        streams, trees, notes = zip(
            *(opened(stack, d, spot) for d in inputs), strict=True
        )
        pairs = [n["pair"] for n in notes]
        check(len(set(n["build"] for n in notes)) == 1, "different builds")
        prices = sorted(set(a for pair in pairs for a in pair))
        shape = describe(spot, prices)
        write(out / "input.json", build_input(spot, profile(prices)))
        try:
            pre = worker(
                ["preflight", out / "input.json", "--cap", CAP], out / "preflight.json"
            )
            admission = pre["admission"]
        except Rejected:
            pre = read(out / "preflight.json")
            check(pre["code"] == "gpu-out-of-memory", "unexpected union refusal")
            admission = pre["code"]
        check(
            pre["publicNodes"] == shape["nodes"]
            and pre["estimatedGpuBufferBytes"] == shape["estimated"]
            and pre["inputSha256"] == digest(out / "input.json"),
            "union plan drift",
        )
        g, t = game(spot, prices)
        t.layouts(g.masks, g.cards)
        setup = now() - start
        results = evaluate_common(g, t, streams, trees, pairs, cfg["workers"])
        for k, n, v in zip(ARMS, notes, results, strict=True):
            check(
                abs(n["lower"] - v["lower"]) < 1e-8,
                "BB BR changed under zero extension",
            )
            check(v["upper"] >= n["lower"] - 1e-8, "union dominance")
            if k == "fixed":
                check(
                    abs(n["ev"]["sb_ev"] - v["sb_ev"]) < 1e-8, "fixed projection drift"
                )
    duration = now() - start
    wall = {k: read(home / (k + "-clock.json"))["seconds"] + duration for k in ARMS}
    write(
        out / "comparison.json",
        dict(
            settings=PIN,
            order=ARMS,
            results=results,
            shape=shape,
            admission=admission,
            setup_s=setup,
            seconds=duration,
            charges_s=wall,
            manifests=[n["manifest"] for n in notes],
            donors={
                str(a): next(k for k, pair in zip(ARMS, pairs) if a in pair)
                for a in prices
            },
        ),
    )
    check(
        duration < cfg["commonSeconds"] and max(wall.values()) < cfg["budgetSeconds"],
        "joint cap",
    )
    print(board, prices, admission, "common seconds", duration, "charged", wall)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("home", type=safe_home)
    p.add_argument("source", type=Path)
    p.add_argument("board", choices=[DEV, HOLDOUT])
    p.add_argument("--start", type=float)
    a = p.parse_args()
    run(a.home, a.source, a.board, a.start if a.start is not None else now())
