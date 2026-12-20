"""Predeclared compactness tradeoff on frozen-response and one-step costs."""

import csv
import gzip
from math import isfinite

from menus import ALL, BY_KEY, OPTIONS, SEATS, W, cells, check, eligible, key, subset

COSTS = ("frozen_loss_bb", "flop_step_bb", "turn_step_bb", "river_step_bb")
# A proxy indifference band, not an EV guarantee. 0.5 milli-bb in a 20 bb pot.
BAND = 0.000025


def from_file(path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8", newline="") as fp:
        return [
            {**r, **{k: float(r[k]) for k in (*COSTS, "br_bb")}}
            for r in csv.DictReader(fp)
        ]


def validate_screen(rows):
    check(len(rows) == 2 * len(ALL), "incomplete menu sweep")
    by = {}
    for s in SEATS:
        q = {BY_KEY[r["menu"]]: r for r in rows if r["seat"] == s}
        check(set(q) == set(ALL), "menu identity")
        for m, r in q.items():
            check(
                all(isfinite(r[c]) and r[c] >= -1e-8 for c in COSTS),
                "invalid menu cost",
            )
            check(abs(q[W]["br_bb"] - r["br_bb"] - r[COSTS[0]]) < 1e-8, "loss identity")
            # Test every single deletion. This also catches an axis transposition.
            for j, option in enumerate(m):
                for part in (0, 1):
                    if len(option[part]) < 2:
                        continue
                    for x in option[part]:
                        new = list(option)
                        new[part] = tuple(y for y in option[part] if y != x)
                        child = m[:j] + (tuple(new),) + m[j + 1 :]
                        check(r["br_bb"] + 1e-8 >= q[child]["br_bb"], "BR monotonicity")
                        check(
                            r[COSTS[j + 1]] <= q[child][COSTS[j + 1]] + 1e-8,
                            "one-step monotonicity",
                        )
        by[s] = q
    return by


def neighbors(m):
    """One nominal edit at a time. An option may collapse into a mandatory jam."""
    for j, current in enumerate(m):
        for o in OPTIONS[j]:
            if current == o:
                continue
            changed = [a for a in (0, 1) if current[a] != o[a]]
            if len(changed) != 1:
                continue
            (p,) = changed
            orig, new = set(current[p]), set(o[p])
            if len(orig - new) > 1 or len(new - orig) > 1:
                continue
            op = "drop" if new < orig else "add" if orig < new else "swap"
            yield j, ("bet", "raise")[p], op, m[:j] + (o,) + m[j + 1 :]


def choose(rows, pot_cbb, band=BAND):
    check(pot_cbb > 0 and isfinite(band) and band >= 0, "bad indifference band")
    raw = validate_screen(rows)
    tol = pot_cbb / 100 * band
    chosen, detail, changes = [], [], []
    candidates = [m for m in ALL if eligible(m)]
    for seat in SEATS:
        q = raw[seat]
        floor = {c: min(q[m][c] for m in candidates) for c in COSTS}

        def risk(m):
            return max(q[m][c] - floor[c] for c in COSTS)

        # Compare like units without adding non-additive local losses. Deterministic ties.
        def order(m):
            return (round(risk(m), 11), round(q[m]["frozen_loss_bb"], 11), m)

        best = min(candidates, key=order)
        passing = [m for m in candidates if risk(m) <= risk(best) + tol + 1e-11]
        pick = min(passing, key=lambda m: (cells(m), *order(m)))
        chosen.append(pick)
        frontier = []
        for count in sorted(set(map(cells, candidates))):
            x = min((m for m in candidates if cells(m) == count), key=order)
            frontier.append(
                dict(
                    slots=count,
                    menu=key(x),
                    riskBB=risk(x),
                    costs={c: q[x][c] for c in COSTS},
                )
            )
        detail.append(
            dict(
                seat=seat,
                selected=key(pick),
                minRiskBB=risk(best),
                floorBB=floor,
                riskBB=risk(pick),
                eligible=len(candidates),
                passing=len(passing),
                frontier=frontier,
            )
        )
        for j, kind, op, other in neighbors(pick):
            changes.append(
                dict(
                    seat=seat,
                    street=("flop", "turn", "river")[j],
                    kind=kind,
                    change=op,
                    selected=key(pick),
                    edited=key(other),
                    br_cost_bb=q[pick]["br_bb"] - q[other]["br_bb"],
                    step_cost_bb=q[other][COSTS[j + 1]] - q[pick][COSTS[j + 1]],
                )
            )
    check(all(subset(m, W) for m in chosen), "outside W")
    return (
        tuple(chosen),
        dict(
            method="minimax-excess-then-sparsity/1",
            bandPot=band,
            bandBB=tol,
            seats=detail,
        ),
        changes,
    )
