"""Post-decision attribution, not used for screening or promotion.

Report conditional frequencies and reach shifts, and bound the value of each
price using the incumbent opponent. No new poker solve or action deletion run.
"""

import argparse
from collections import Counter
from time import perf_counter as now

import numpy as np

from measure import ARMS, DEV, HOLDOUT, safe_home, read, write
from spot import check, digest
from game import compatible, joint
from evaluate import top_policy, flop_reach
from reader import metadata
from union import evaluate_common

TAGS = (
    "two_pair_plus",
    "top_or_overpair",
    "other_pair",
    "unpaired_four_flush_or_straight_draw",
    "unpaired_other",
)


def classify(hand, board):
    ranks = "23456789TJQKA"
    cards = [hand[:2], hand[2:], *board]
    values = [ranks.index(c[0]) + 2 for c in cards]
    freq = Counter(values)
    suits = Counter(c[1] for c in cards)
    available = set(values)
    if 14 in available:
        available.add(1)
    connected = max(sum(v in available for v in range(i, i + 5)) for i in range(1, 11))
    flush = max(suits.values())
    check(len(set(values[2:])) == 3, "labels require an unpaired board")
    if len(freq) <= 3 or connected == 5 or flush == 5:
        return TAGS[0]
    if len(freq) == 4:
        return TAGS[
            1 if max(v for v, k in freq.items() if k > 1) >= max(values[2:]) else 2
        ]
    return TAGS[3 if connected == 4 or flush == 4 else 4]


def marginal(g, w, seat):
    return np.asarray(w[seat]) * np.asarray(
        compatible(g.masks[seat], g.masks[1 - seat], w[1 - seat])
    )


def detail(g, t, top):
    pol = top_policy(t, top)
    reaches = flop_reach(t, g.weights, pol)
    ip = dict(t.trunk[0].edges)[0]
    node = t.trunk[ip]
    tags = np.asarray([classify(hand, g.spec["board"]) for hand in g.hands[1]])
    orig = joint(g.masks, g.weights)
    via = marginal(g, reaches[ip], 1)
    check(abs(via.sum() - joint(g.masks, reaches[ip])) < 1e-8, "conditional mass")
    groups = []
    for tag in TAGS:
        mask = tags == tag
        mass = via[mask].sum()
        check(mass > 0, "empty texture group")
        groups.append(
            dict(
                group=tag,
                pct_of_reach=float(100 * mass / via.sum()),
                action_pct=[float(100 * (via[mask] @ x[mask]) / mass) for x in pol[ip]],
            )
        )
    branches = []
    for k, (a, j) in enumerate(node.edges):
        prob = joint(g.masks, reaches[j])
        check(abs(prob - via @ pol[ip][k]) < 1e-8, "ip flow")
        if prob < 1e-12:
            branches.append(dict(cbb=a, pct=0, used=False))
            continue
        mix = {
            tag: float(100 * via[tags == tag] @ pol[ip][k, tags == tag] / prob)
            for tag in TAGS
        }
        item = dict(
            cbb=a, pct=float(100 * prob / via.sum()), used=True, composition_pct=mix
        )
        if a:
            responses = []
            for move, d in t.trunk[j].edges:
                child = joint(g.masks, reaches[d])
                action = (
                    "fold"
                    if move == -2
                    else "call"
                    if move == -1
                    else "jam"
                    if move == g.stack
                    else "raise"
                )
                row = dict(
                    action=action,
                    to_cbb=move if move > 0 else None,
                    pct=100 * child / prob,
                )
                if move == -1 and child > 1e-12:
                    chance = t.trunk[d]
                    check(
                        chance.kind == "c" and chance.amount == g.pot + 2 * a,
                        "call pot",
                    )
                    row.update(
                        pot_cbb=chance.amount, remaining_cbb=g.cap(chance.amount)
                    )
                    # Marginal shifts include both action likelihoods AND blockers.
                    tv = []
                    for s in (0, 1):
                        after = marginal(g, reaches[d], s)
                        before = marginal(g, reaches[ip], s)
                        check(
                            abs(after.sum() - child) < 1e-8, "incompatible call reach"
                        )
                        tv.append(
                            float(
                                0.5 * np.abs(after / child - before / via.sum()).sum()
                            )
                        )
                    row["tv_after_call_vs_before_bet"] = tv
                responses.append(row)
            check(
                abs(sum(r["pct"] for r in responses) - 100) < 1e-7, "BB response flow"
            )
            item["responses"] = responses
        branches.append(item)
    return dict(
        check_probability=float(via.sum() / orig), groups=groups, branches=branches
    )


def explain(folder):
    start = now()
    v = read(folder / "result.json")
    with (folder / "policy.rlp").open("rb") as fp:
        g, t, s = metadata(fp, v["manifest"])
        fp.seek(0)
        top = np.fromfile(fp, dtype="<f4", count=t.units[0])
        report = detail(g, t, top)
        fp.seek(0)
        (narrow,) = evaluate_common(g, t, [fp], [t], [v["pair"]], 4)
    check(
        abs(v["upper"] - narrow["upper"]) < 1e-8
        and abs(v["lower"] - narrow["lower"]) < 1e-8,
        "self audit mismatch",
    )
    for choice, branch in zip(
        narrow["options"]["actions"], report["branches"], strict=True
    ):
        check(
            choice["cbb"] == branch["cbb"]
            and abs(choice["frequency_pct"] - branch["pct"]) < 1e-7,
            "frequency unit mismatch",
        )
        if choice["cbb"]:
            # Any BB policy supplies an upper bound for the smaller game.
            without = v["upper"] - choice["unique_bb"]
            branch.update(
                unique_bb=choice["unique_bb"],
                single_upper_bb=without,
                strict_best_pct=choice["strict_best_pct"],
                value_floor_bb=max(0.0, v["lower"] - without),
            )
    return dict(
        **report,
        manifest=s["manifestSha256"],
        pair=v["pair"],
        mix_tv=narrow["options"]["mix_tv"],
        seconds=now() - start,
    )


def interpret(home, board, out):
    d = home / board
    check(read(d / "complete.json")["ok"], "not yet sealed")
    result = {}
    for arm in ARMS:
        result[arm] = explain(d / arm / "final")
    write(out, dict(board=board, anchor=digest(d / "complete.json"), arms=result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("home", type=safe_home)
    p.add_argument("out", type=safe_home)
    p.add_argument("--board", choices=[DEV, HOLDOUT])
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    for board in [a.board] if a.board else [DEV, HOLDOUT]:
        interpret(a.home, board, a.out / (board + ".json"))
