"""Independent finite-price supplement. No training or feedback to the tournament.

For each preselected BB policy, replay every additional price at its true BB
check reach. Values are handwise counterfactual IP responses times deal mass.
Only scalar sums and whole-file identities leave the private analysis.
"""

import argparse
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from time import perf_counter as now

import numpy as np

from measure import ARMS, DEV, HOLDOUT, safe_home
from spot import check, digest, read
from run import pool
from query import verified
from search import GAP
from menus import table, write
from game import joint
from audit import bank_sizes
from evaluate import Bank, combine, flop_reach, legal_bits, resident, top_policy
from union import backup


@dataclass
class Opponent:
    label: str
    root: np.ndarray
    lead: float
    price: dict
    source: dict

    def value(self, menu):
        options = [self.price[a] for a in (0, *menu)]
        return self.lead + float(np.maximum.reduce(options).sum())


def branch(g, t, fp, top, bb, workers=4, direct=False):
    """One narrow stream, with BB's root replaced *before* propagating reach."""
    check(np.max(np.abs(bb.sum(axis=0) - 1.0)) < 1e-12, "root not normalized")
    check(list(dict(t.trunk[0].edges)) == [0, 250], "BB action identity")
    p = dict(top)
    p[0] = bb
    reach = flop_reach(t, g.weights, p)
    flags = legal_bits(g, t, False)
    sizes = bank_sizes(t)
    bank = Bank(g, t, flags, reach, (1, 1, 1), direct)
    fp.seek(4 * sizes[0])
    values, _ = combine(bank, fp, sizes, workers)
    check(fp.tell() == t.state // 2, "short private replay")
    q, lead = backup(g, t, reach, bank, values)
    factor = np.asarray(g.weights[1]) / (100 * joint(g.masks, g.weights))
    return {a: x * factor for a, x in q.items()}, float(lead @ factor)


def references(folder, archive, common):
    """Donors at every added price follow the published order."""
    seen, finals = pool(folder)
    keys = sorted(set(seen) - set(finals))
    names = [f"{a}/final" for a in ARMS] + [f"audit/{a}-{b}" for a, b in keys]
    refs, measured, logs = [], {}, []
    anchor = None
    # Native prices owned by a reference take priority, including shared bets.
    for arm in ARMS:
        base = folder / arm / "final"
        with verified(base) as (fp, g, t, r):
            if anchor is None:
                anchor = (g.spec["board"], g.masks, g.weights, r["build"])
            check(
                anchor == (g.spec["board"], g.masks, g.weights, r["build"]),
                "deal identity",
            )
            top = top_policy(t, np.fromfile(fp, "<f4", count=t.units[0]))
            refs.append(
                Opponent(
                    arm, top[0], 0.0, {}, {a: f"{arm}/final" for a in (0, *r["pair"])}
                )
            )
    for name in names:
        tic = now()
        d = folder / name
        resident(read(d / "receipt.json"))
        if name.startswith("audit/"):
            check(
                read(d / "done.json")["sha"] == digest(d / "result.json"),
                "unfinished or changed audit",
            )
        with verified(d, archive) as (fp, g, t, r):
            check(
                anchor == (g.spec["board"], g.masks, g.weights, r["build"]),
                "mismatched donor",
            )
            pair = tuple(r["pair"])
            measured.setdefault(pair, r)
            top = top_policy(t, np.fromfile(fp, "<f4", count=t.units[0]))
            replays = 0
            native = None
            for ref in refs:
                target = [
                    a for a in (0, *pair) if ref.source.setdefault(a, name) == name
                ]
                if not target:
                    continue
                q, lead = branch(g, t, fp, top, ref.root)
                replays += 1
                check(set(q) == {0, *pair}, "wrong donor edge")
                for a in target:
                    ref.price[a] = q[a]
                if 0 in target:
                    native = ref
                    check(np.array_equal(ref.root, top[0]), "own root")
                    ref.lead = lead
                    check(
                        abs(ref.value(pair) - r["upper"]) < 1e-8,
                        "native upper mismatch",
                    )
            if native is None:
                # The original opponent also restricts to a legal policy in
                # either singleton. Use it without extrapolating its root.
                q, lead = branch(g, t, fp, top, top[0])
                replays += 1
                native = Opponent(name, top[0], lead, q, {})
            check(abs(native.value(pair) - r["upper"]) < 1e-8, "native upper replay")
            single = {str(a): native.value((a,)) for a in pair}
            logs.append(
                dict(
                    singleton_upper=single,
                    job=name,
                    manifest=r["manifest"],
                    replays=replays,
                    seconds=now() - tic,
                )
            )
        print(folder.name, name, "streams", replays, round(now() - tic, 2), flush=True)
    check(set(measured) == set(seen), "coverage")
    prices = sorted(set(x for pair in seen for x in pair))
    for ref in refs:
        check(sorted(ref.price) == [0, *prices], "missing price")
    # Compare branch-at-a-time replay to the literal union of the finalists.
    fixed = refs[0]
    for x in common["results"]:
        opts = x["options"]
        v = fixed.value(x["pair"])
        check(abs(opts["pair_br"] - v) < 1e-8, "common pair BR")
        check(
            abs(opts["all_br"] - fixed.value(common["shape"]["prices"])) < 1e-8,
            "common all BR",
        )
        for item in opts["extra"]:
            check(
                abs(item["gain_bb"] + v - fixed.value([*x["pair"], item["cbb"]]))
                < 1e-8,
                "extra price BR",
            )
        for a in opts["actions"]:
            if a["cbb"]:
                left = [u for u in x["pair"] if u != a["cbb"]]
                check(abs(a["unique_bb"] + fixed.value(left) - v) < 1e-8, "pivotal BR")
    return refs, measured, prices, logs


def enumerate_menus(refs, measured, prices, singletons=None):
    rows = {}
    for count in (1, 2, 3):
        for menu in combinations(prices, count):
            own = {r.label: r.value(menu) for r in refs}
            native = singletons.get(menu[0]) if count == 1 and singletons else None
            upper = min(
                [
                    *([native] if native is not None else []),
                    *own.values(),
                    *[x["upper"] for p, x in measured.items() if set(menu) <= set(p)],
                ]
            )
            floor = max(
                [x["lower"] for p, x in measured.items() if set(p) <= set(menu)],
                default=None,
            )
            check(floor is None or floor <= upper + 1e-8, "invalid cross-menu interval")
            rows[menu] = dict(
                count=count,
                menu_cbb="+".join(map(str, menu)),
                fits_gap=all(b - a >= GAP for a, b in zip(menu, menu[1:])),
                tested=menu in measured,
                native_singleton_upper=native,
                **{f"vs_{k}": v for k, v in own.items()},
                floor=floor,
                upper=upper,
            )
    return rows


def summarize(rows, measured, prices, main, all_prices):
    best = max(r["lower"] for r in measured.values())
    result = {}
    for group, k in (("one", 1), ("two", 2), ("two_gap", 2), ("three", 3)):
        use = [
            x
            for x in rows.values()
            if x["count"] == k and (group != "two_gap" or x["fits_gap"])
        ]
        result[group] = dict(
            count=len(use),
            best_upper=max(x["upper"] for x in use),
            below_best_floor=sum(x["upper"] < best - 1e-7 for x in use),
        )
    best_single = result["one"]["best_upper"]
    result["all_prices"] = all_prices
    check(
        min(result["all_prices"].values()) >= result["three"]["best_upper"] - 1e-8,
        "grand union upper",
    )
    result["best_measured_floor"] = best
    result["two_over_one_min"] = max(0, best - best_single)
    result["three_over_two_max"] = max(0, result["three"]["best_upper"] - best)
    result["arms"] = {}
    for label, menu in main.items():
        v = measured[menu]
        adds = []
        for a in prices:
            if a in menu:
                continue
            u = rows[tuple(sorted((*menu, a)))]["upper"]
            adds.append(dict(cbb=a, value_gain_max=max(0.0, u - v["lower"])))
        result["arms"][label] = dict(
            pair=list(menu),
            trained_upper=v["upper"],
            tightened_upper=rows[menu]["upper"],
            floor=v["lower"],
            keep_at_least=[
                max(0.0, v["lower"] - rows[(a,)]["upper"]) for a in reversed(menu)
            ],
            third_at_most=max(q["value_gain_max"] for q in adds),
            added=adds,
        )
    return result


def study(home, board, out, archive):
    tic = now()
    folder = home / board
    cmp = read(folder / "common/comparison.json")
    refs, measured, prices, logs = references(folder, archive, cmp)
    singletons = {
        a: min(
            z["singleton_upper"][str(a)] for z in logs if str(a) in z["singleton_upper"]
        )
        for a in prices
    }
    rows = enumerate_menus(refs, measured, prices, singletons)
    main = {k: tuple(v["pair"]) for k, v in zip(ARMS, cmp["results"], strict=True)}
    summary = summarize(
        rows, measured, prices, main, {r.label: r.value(prices) for r in refs}
    )
    table(out / (board + ".csv"), list(rows.values()))
    write(
        out / (board + ".json"),
        dict(
            board=board,
            complete=digest(folder / "complete.json"),
            prices=prices,
            donors={r.label: r.source for r in refs},
            summary=summary,
            logs=logs,
            seconds=now() - tic,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("home", type=safe_home)
    p.add_argument("out", type=safe_home)
    p.add_argument("--archive", type=Path)
    p.add_argument("--board", choices=[DEV, HOLDOUT])
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    for b in [a.board] if a.board else [DEV, HOLDOUT]:
        study(a.home, b, a.out, a.archive)
