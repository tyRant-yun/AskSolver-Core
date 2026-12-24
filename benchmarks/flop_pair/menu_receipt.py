"""Read sealed P1/P1-T tables and propose bounded research jobs, never a solve.

CLI addresses *historic case IDs*, not arbitrary user spots. It cannot edit a
product menu. The two candidate amounts are a joint arm, not independent EVs.
"""

import argparse
import csv
import hashlib
import io
import json
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROUTES = "tables/routes.csv"
TRANSFER = "transfer/tables/routes.csv"
OPENINGS = "tables/openings.csv"
STEPS = "tables/steps.csv"
TRANSFER_STEPS = "transfer/tables/steps.csv"
CASES = {"8h7d2c", "Ks9s4h", "QsJhTd"}
# Historical P1 domain in centiblinds, NOT a product legality rule.
LOW, HIGH, GAP = 100, 750, 60


def read_table(source):
    expected = json.loads((HERE / "results-index.json").read_text())[source]
    data = (HERE / "results" / source).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{source}: sealed bytes differ, refuse receipt")
    return list(csv.DictReader(io.StringIO(data.decode("utf-8")))), expected


def screen(frequency, unique, floor_pct, floor_bb):
    if frequency is None or unique is None:
        return "evidence-missing"
    if frequency >= floor_pct or unique >= floor_bb:
        return "protect-for-probe"
    return "test-removal-not-pruned"


def interval(a, b):
    # A and B each have a lower/upper bound in their OWN restricted game.
    return [a[0] - b[1], a[1] - b[0]]


def offsets(anchor, observed, radius):
    """Hold partner fixed. Bound to at most four fresh neighbours, no extrapolated EV."""
    if type(radius) is not int or radius <= 0:
        raise ValueError("radius must be positive integer cbb")
    out = []
    for axis in (0, 1):
        for sign in (-1, 1):
            pair = list(anchor)
            pair[axis] += sign * radius
            if (
                LOW <= pair[0] <= pair[1] - GAP
                and pair[1] <= HIGH
                and tuple(pair) not in observed
            ):
                out.append(pair)
    return out


def amount_pair(menu):
    # P1 pot = 500 cbb: one percentage point is exactly 5 cbb.
    values = [Decimal(s.removesuffix("%")) * 5 for s in menu.split("+")]
    if len(values) != 2 or not all(n == n.to_integral_value() for n in values):
        raise ValueError("not an exact two-size P1 witness")
    return tuple(map(int, values))


def receipt(board, radius=10, floor_pct=0.1, floor_bb=0.01):
    if board not in CASES:
        raise ValueError("unknown historical case; no recommendation")
    if not 0 < floor_pct <= 100 or not 0 < floor_bb < float("inf"):
        raise ValueError("positive finite thresholds required")
    idx = {}

    def table(path):
        rows, idx[path] = read_table(path)
        return [r for r in rows if r["board"] == board]

    is_transfer = board != "8h7d2c"
    rs = table(TRANSFER if is_transfer else ROUTES)
    name = "route" if is_transfer else "arm"
    arms = {r[name]: r for r in rs}
    chosen = arms["adaptive"]
    anchor = amount_pair(chosen["menu"])
    steps = table(TRANSFER_STEPS if board == "QsJhTd" else STEPS)
    seen = {(int(r["small"]), int(r["large"])) for r in steps}
    seen.update(amount_pair(r["menu"]) for r in rs)
    if is_transfer and board == "Ks9s4h":
        seen.update(amount_pair(r["menu"]) for r in table(ROUTES))
    actions = {
        int(r["cbb"]): r
        for r in table(OPENINGS)
        if r["arm"] == "adaptive" and r["menu"] == chosen["menu"]
    }
    costs, chance, bounds = {}, {}, {}
    for k, r in arms.items():
        costs[k] = float(r["charged_s"])
        chance[k] = r["joint_status" if is_transfer else "common_status"]
        bounds[k] = [float(r["L"]), float(r["U"])]
    guard = []
    for a in anchor:
        row = actions.get(a)
        f = float(row["frequency_pct"]) if row else None
        u = float(row["unique_bb"]) if row else None
        guard.append(
            dict(
                cbb=a,
                frequency_pct=f,
                frozen_opponent_unique_bb=u,
                signal=screen(f, u, floor_pct, floor_bb),
            )
        )
    return dict(
        format="asksolver.historical-menu-receipt/1",
        board=board,
        production_recommendation=None,
        status="research-candidates-only",
        protocol="P1 / SB after BB check / historical pinned SRP",
        reference=json.loads((HERE / "settings-v1.json").read_text())["source"],
        pot_cbb=500,
        behind_cbb=2750,
        thresholds={"frequency_pct": floor_pct, "unique_bb_per_hand": floor_bb},
        historical_anchor_cbb=anchor,
        action_signals=guard,
        charged_seconds=costs,
        restricted_delta_bb_vs={
            k: interval(bounds["adaptive"], v)
            for k, v in bounds.items()
            if k != "adaptive"
        },
        common_tree_gpu_status=chance,
        sources_sha256=idx,
        radius_cbb=radius,
        untested_local_pairs_cbb=offsets(anchor, seen, radius),
        singleton_ablation_jobs_cbb=[
            [a]
            for a in anchor
            if any(
                g["cbb"] != a and g["signal"] == "test-removal-not-pruned"
                for g in guard
            )
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("historical_board", choices=sorted(CASES))
    p.add_argument("--radius-cbb", type=int, default=10)
    a = p.parse_args()
    print(
        json.dumps(receipt(a.historical_board, a.radius_cbb), indent=2, allow_nan=False)
    )
