"""Post hoc: two trained menus quote the same price. Does BB respond alike?

Read the authenticated policies, matching actual prices and physical hand
identities. Only aggregate results leave the private replay. No new solve.
"""

import argparse
from itertools import combinations
from pathlib import Path
from time import perf_counter as now
import numpy as np

from interpret import marginal
from evaluate import flop_reach, top_policy
from game import joint
from measure import DEV, HOLDOUT, safe_home
from menus import write
from query import verified
from run import pool
from spot import check, read


def tv(a, b):
    return float(np.abs(a - b).sum() * 0.5)


def split(x, y, a, b):
    """x,y are posterior BB hand masses. a,b are handwise response columns."""
    for p, s in ((x, a), (y, b)):
        check(np.all(p >= 0) and abs(p.sum() - 1) < 1e-9, "posterior mass")
        check(
            np.all(s >= 0) and np.allclose(s.sum(axis=0), 1, rtol=0, atol=1e-9),
            "response probabilities",
        )
    shared = np.minimum(x, y)
    overlap = float(shared.sum())
    check(overlap > 0, "disjoint BB reach")
    before, after = a @ x, b @ y
    same_hands = (b - a) @ shared
    unmatched = b @ (y - shared) - a @ (x - shared)
    check(np.max(np.abs(after - before - same_hands - unmatched)) < 1e-9, "flow split")
    return dict(
        reach_overlap=overlap,
        policy_tv_on_overlap=float(0.5 * np.abs(b - a).sum(axis=0) @ shared / overlap),
        before=before.tolist(),
        after=after.tolist(),
        shared_change=same_hands.tolist(),
        residual_change=unmatched.tolist(),
    )


def snapshot(folder, archive):
    with verified(folder, archive) as (fp, g, t, r):
        policy = top_policy(t, np.fromfile(fp, "<f4", count=t.units[0]))
        reach = flop_reach(t, g.weights, policy)
        out = {}

        def distributions(i):
            mass = joint(g.masks, reach[i])
            check(mass > 1e-12, "unreached action")
            p, q = (marginal(g, reach[i], seat) / mass for seat in (0, 1))
            check(max(abs(z.sum() - 1) for z in (p, q)) < 1e-9, "wrong reach")
            return p, q

        node = dict(t.trunk[0].edges)[0]
        for price, j in t.trunk[node].edges:
            if not price:
                continue
            edges = dict(t.trunk[j].edges)
            out[price] = (
                list(edges),
                policy[j],
                distributions(j),
                distributions(edges[-1]),
            )
        return (g.spec["board"], g.masks, g.weights, r["build"]), out


def study(home, board, out, archive):
    start = now()
    d = home / board
    seen, finals = pool(d)
    paths = {k: d / "audit" / ("%d-%d" % k) for k in seen}
    paths.update(finals)
    loaded, rows = {}, []
    for left, right in combinations(sorted(seen), 2):
        same = set(left).intersection(right)
        if not same:
            continue
        (bet,) = same
        for k in (left, right):
            if k not in loaded:
                loaded[k] = snapshot(paths[k], archive)
        (one, xs), (two, ys) = loaded[left], loaded[right]
        actions, a, x, p = xs[bet]
        other, b, y, q = ys[bet]
        check(
            one == two and actions == other, "input, hand order, or legal moves changed"
        )
        rows.append(
            dict(
                held=bet,
                earlier=list(left),
                later=list(right),
                responses=actions,
                ip_tv_after_bet=tv(x[1], y[1]),
                bb_tv_after_call=tv(p[0], q[0]),
                ip_tv_after_call=tv(p[1], q[1]),
                **split(x[0], y[0], a, b),
            )
        )
    logs = {
        paths[k].relative_to(d).as_posix(): read(paths[k] / "result.json")["manifest"]
        for k in sorted(loaded)
    }
    out.mkdir(parents=True, exist_ok=True)
    write(
        out / (board + ".json"),
        dict(board=board, sources=logs, rows=rows, seconds=now() - start),
    )
    print(board, len(rows), "same-price comparisons", len(logs), "policies read")


def check_shifts(report, jobs):
    """Verify scalar identities and aggregate responses against raw flow logs."""
    full = {
        tuple(j["result"]["pair"]): j
        for j in jobs.values()
        if j["result"]["phase"] != "screen"
    }
    expected = [(a, b) for a, b in combinations(sorted(full), 2) if set(a) & set(b)]
    sources = {
        full[x]["label"]: full[x]["result"]["manifest"] for p in expected for x in p
    }
    check(sources == report["sources"], "response archive identity")
    for (x, y), row in zip(expected, report["rows"], strict=True):
        bet = row["held"]
        check(
            set(x) & set(y) == {bet}
            and list(x) == row["earlier"]
            and list(y) == row["later"],
            "response pair identity",
        )
        for k, w in [(x, "before"), (y, "after")]:
            rec = full[k]
            check(
                row["responses"] == rec["result"]["shape"]["replies"][str(bet)],
                "response identity",
            )
            (f,) = [
                n
                for n in rec["flow"]["flop"]
                if n["seat"] == 0 and n["actions"] == row["responses"]
            ]
            check(
                np.max(np.abs(np.array(f["children"]) / f["probability"] - row[w]))
                < 1e-8,
                "response aggregate",
            )
        overlap = row["reach_overlap"]
        check(
            all(
                0 <= row[k] <= 1 + 1e-9
                for k in (
                    "ip_tv_after_bet",
                    "ip_tv_after_call",
                    "bb_tv_after_call",
                    "reach_overlap",
                    "policy_tv_on_overlap",
                )
            ),
            "distance",
        )
        u, v = np.asarray(row["shared_change"]), np.asarray(row["residual_change"])
        check(
            abs(u.sum()) + abs(v.sum()) < 1e-8
            and max(abs(u + v - (np.array(row["after"]) - row["before"]))) < 1e-8
            and max(abs(v)) <= 1 - overlap + 1e-8
            and 0.5 * abs(u).sum() <= overlap * row["policy_tv_on_overlap"] + 1e-8,
            "matched response decomposition",
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("home", type=safe_home)
    ap.add_argument("out", type=safe_home)
    ap.add_argument("--archive", type=Path)
    ap.add_argument("--board", choices=[DEV, HOLDOUT])
    args = ap.parse_args()
    for board in [args.board] if args.board else [DEV, HOLDOUT]:
        study(args.home, board, args.out, args.archive)
