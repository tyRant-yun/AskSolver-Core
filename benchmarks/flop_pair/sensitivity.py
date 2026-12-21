"""Post-selection sensitivity of the joint judge to all BB donor priorities.

No new monetary actions, hidden challengers or training. The original common
evaluation is immutable. The union evaluator streams only existing finalists.
"""

import argparse
from contextlib import ExitStack
from itertools import permutations
from pathlib import Path
from time import perf_counter

from measure import ARMS, DEV, HOLDOUT
from menus import table, write
from spot import check, digest, game, read, reference
from union import evaluate_common, opened


def plans(pairs):
    """A BB is specified by its prehistory donor and donor at each price."""
    prices = sorted({a for pair in pairs.values() for a in pair})
    groups = {}
    for order in permutations(ARMS):
        owners = {str(a): next(k for k in order if a in pairs[k]) for a in prices}
        key = (order[0], *owners.values())
        groups.setdefault(key, dict(owners=owners, orders=[]))["orders"].append(
            list(order)
        )
    return list(groups.values())


def generate(home, source, board, out):
    start = perf_counter()
    base = home / board
    anchor = base / "common/comparison.json"
    common = read(anchor)
    spot = reference(source, board)[0]
    with ExitStack() as stack:
        docs = {k: opened(stack, base / k / "final", spot) for k in ARMS}
        check(
            [docs[k][2]["manifest"] for k in ARMS] == common["manifests"],
            "different source",
        )
        pairs = {k: docs[k][2]["pair"] for k in ARMS}
        g, t = game(spot, sorted({a for pair in pairs.values() for a in pair}))
        t.layouts(g.masks, g.cards)
        runs = plans(pairs)
        setup = perf_counter() - start
        for plan in runs:
            tic = perf_counter()
            priority = plan["orders"][0]
            streams, trees, _ = zip(*(docs[k] for k in priority), strict=True)
            for fp in streams:
                fp.seek(0)
            values = evaluate_common(
                g, t, streams, trees, [pairs[k] for k in priority], workers=2
            )
            plan["results"] = dict(zip(priority, values, strict=True))
            plan["seconds"] = perf_counter() - tic
            print(board, priority, round(plan["seconds"], 2), flush=True)
    write(
        out / (board + ".json"),
        dict(
            board=board,
            reference=digest(anchor),
            manifests=common["manifests"],
            setup_s=setup,
            total_s=perf_counter() - start,
            plans=runs,
        ),
    )


def summarize(folder, main, output):
    from evidence import safe_json
    from verify_pair import close, original_digest

    rows = []
    for b in (DEV, HOLDOUT):
        common = read(main / b / "control.json")["common"]
        data = read(folder / (b + ".json"))
        safe_json(data)
        check(
            data["board"] == b
            and data["reference"] == original_digest(common)
            and data["manifests"] == common["manifests"],
            "joint anchor",
        )
        initial = dict(zip(ARMS, common["results"], strict=True))
        expected = plans({k: v["pair"] for k, v in initial.items()})
        check(
            0 < data["setup_s"] < data["total_s"]
            and sum(r["seconds"] for r in data["plans"]) + data["setup_s"]
            <= data["total_s"],
            "invalid duration",
        )
        for code, (actual, spec) in enumerate(
            zip(data["plans"], expected, strict=True)
        ):
            check(
                all(actual[k] == v for k, v in spec.items()) and actual["seconds"] > 0,
                "changed donor",
            )
            obs = actual["results"]
            preferred = spec["orders"][0]
            check(set(obs) == set(ARMS), "coverage")
            upper = obs["fixed"]["sb_br"]
            for k in ARMS:
                v = obs[k]
                check(
                    v["pair"] == initial[k]["pair"]
                    and v["lower"]
                    <= v["sb_ev"] + 1e-8
                    <= v["options"]["pair_br"] + 2e-8
                    <= upper + 3e-8,
                    "BR order",
                )
                close(v["lower"], initial[k]["lower"])
                close(v["lower"], -v["bb_br"])
                close(v["sb_ev"], -v["bb_ev"])
                close(v["upper"], upper)
                close(v["sb_br"], upper)
                close(v["half_pct"], (upper - v["lower"]) * 10)
                close(v["options"]["all_br"], upper)
                close(v["options"]["missing_bb"], upper - v["options"]["pair_br"])
                if code == 0:
                    for field in ("sb_ev", "bb_br", "sb_br", "half_pct"):
                        close(v[field], initial[k][field])
            a, other = obs["adaptive"], obs["locked"]
            rows.append(
                dict(
                    board=b,
                    prehistory=preferred[0],
                    owner117=spec["owners"]["117"],
                    orders=len(spec["orders"]),
                    ip_br=upper,
                    ev_fixed=obs["fixed"]["sb_ev"],
                    ev_locked=other["sb_ev"],
                    ev_adaptive=a["sb_ev"],
                    ev_diff=a["sb_ev"] - other["sb_ev"],
                    security_diff=a["lower"] - other["lower"],
                    half_fixed_pct=obs["fixed"]["half_pct"],
                    half_locked_pct=other["half_pct"],
                    half_adaptive_pct=a["half_pct"],
                    repeat_s=actual["seconds"],
                )
            )
        print(
            b,
            len(expected),
            "distinct joint BB policies",
            round(data["total_s"], 2),
            "s",
        )
    table(output, rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("home", type=Path)
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    from spot import HERE

    ap.add_argument("--main", type=Path, default=HERE / "results/evidence")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for b in (DEV, HOLDOUT):
        generate(args.home, args.source, b, args.output)
    summarize(args.output, args.main, args.output / "comparison.csv")
