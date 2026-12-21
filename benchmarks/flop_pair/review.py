"""Offline verification of the complete report, with no CUDA or private inputs."""

import argparse
import csv
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from bounds import summarize
from charts import figures
from evidence import safe_json
from measure import ARMS, DEV, HOLDOUT, HERE
from menus import check, read, digest
from search import GAP
from spot import BEHIND, POT, ROOT
from tables import derive
from verify_pair import verify, close, original_digest


def inventory(root):
    return {
        p.relative_to(root).as_posix(): digest(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def equal_trees(actual, expected):
    check(
        inventory(actual) == inventory(expected),
        f"derived output changed in {expected.name}",
    )


def explanations(root, b, c, jobs):
    e = read(root / "explain" / (b + ".json"))
    safe_json(e)
    check(
        e["board"] == b and e["anchor"] == original_digest(c["completed"]),
        "explanation anchor",
    )
    for k in ARMS:
        z = e["arms"][k]
        j = jobs[k + "/final"]
        x = j["result"]
        check(
            z["manifest"] == x["manifest"] and z["pair"] == x["pair"],
            "explanation game",
        )
        check(0 <= z["mix_tv"] <= 1, "mixture distance")
        flow = j["flow"]
        rows = {n["node"]: n for n in flow["flop"]}
        ip = rows[flow["ip_node"]]
        close(z["check_probability"], ip["probability"])
        close(sum(g["pct_of_reach"] for g in z["groups"]), 100)
        for g in z["groups"]:
            close(sum(g["action_pct"]), 100)
        for i, (a, r) in enumerate(zip(ip["actions"], z["branches"], strict=True)):
            check(a == r["cbb"], "price order")
            close(r["pct"], 100 * ip["children"][i] / ip["probability"])
            for g in z["groups"]:
                close(
                    r["pct"] * r["composition_pct"][g["group"]],
                    g["pct_of_reach"] * g["action_pct"][i],
                    1e-7,
                )
            if not a:
                continue
            close(r["single_upper_bb"] + r["unique_bb"], x["upper"])
            close(r["value_floor_bb"], max(0.0, x["lower"] - r["single_upper_bb"]))
            offer = x["shape"]["replies"][str(a)]
            (node,) = [
                n
                for n in rows.values()
                if n["seat"] == 0
                and n["actions"] == offer
                and abs(n["probability"] - ip["children"][i]) < 1e-10
            ]
            for key, p, response in zip(
                offer, node["children"], r["responses"], strict=True
            ):
                close(response["pct"], 100 * p / node["probability"])
                if key == -1:
                    check(
                        response["action"] == "call"
                        and response["pot_cbb"] == POT + 2 * a
                        and response["remaining_cbb"] == BEHIND - a,
                        "paid pot or stack",
                    )
                if key > 0:
                    check(response["to_cbb"] == key, "raise amount")


def finite(root, b, c, jobs):
    z = read(root / "bounds" / (b + ".json"))
    safe_json(z)
    check(
        z["board"] == b and z["complete"] == original_digest(c["completed"]),
        "finite set anchor",
    )
    main = {k: tuple(jobs[k + "/final"]["result"]["pair"]) for k in ARMS}
    measured = {
        tuple(j["result"]["pair"]): j["result"]
        for j in jobs.values()
        if j["result"]["phase"] != "screen"
    }
    prices = sorted({a for m in measured for a in m})
    check(prices == z["prices"], "price coverage")
    native = {}
    receipts = {
        k: j["result"]["manifest"]
        for k, j in jobs.items()
        if j["result"]["phase"] != "screen"
    }
    check(receipts == {v["job"]: v["manifest"] for v in z["logs"]}, "unbound opponent")
    for v in z["logs"]:
        donor = jobs[v["job"]]["result"]
        check(set(v["singleton_upper"]) == set(map(str, donor["pair"])), "native price")
        for a, u in v["singleton_upper"].items():
            check(u <= donor["upper"] + 1e-8, "singleton dominance")
            native[int(a)] = min(native.get(int(a), u), u)
    for k in ARMS:
        source = z["donors"][k]
        check(set(source) == set(map(str, [0, *prices])), "donor coverage")
        for a, s in source.items():
            first = next(
                v["job"]
                for v in z["logs"]
                if int(a) in (0, *jobs[v["job"]]["result"]["pair"])
            )
            expected = k + "/final" if int(a) in (0, *main[k]) else first
            check(s == expected, "donor order")
    with (root / "bounds" / (b + ".csv")).open(encoding="utf8") as fp:
        items = list(csv.DictReader(fp))
    rows = {}
    for r in items:
        m = tuple(map(int, r["menu_cbb"].split("+")))
        fits = all(y - x >= GAP for x, y in zip(m, m[1:]))
        check(
            r["fits_gap"] == str(fits)
            and r["tested"] == str(m in measured)
            and int(r["count"]) == len(m),
            "row labels",
        )
        values = [float(r["vs_" + k]) for k in ARMS]
        for k, v in zip(ARMS, values, strict=True):
            if m == main[k]:
                close(v, measured[m]["upper"], 1e-8)
        if len(m) == 1:
            close(float(r["native_singleton_upper"]), native[m[0]])
            values.append(native[m[0]])
        lo = [x["lower"] for pair, x in measured.items() if set(pair) <= set(m)]
        hi = [x["upper"] for pair, x in measured.items() if set(m) <= set(pair)]
        upper = min(values + hi)
        close(float(r["upper"]), upper)
        if lo:
            close(float(r["floor"]), max(lo))
            check(max(lo) <= upper + 1e-8, "crossed bounds")
        else:
            check(not r["floor"], "unmeasured lower")
        rows[m] = dict(count=len(m), fits_gap=fits, upper=upper)
    check(
        len(items) == len(rows)
        and set(rows) == {m for k in (1, 2, 3) for m in combinations(prices, k)},
        "missing bound",
    )
    calc = summarize(rows, measured, prices, main, z["summary"]["all_prices"])
    check(calc == z["summary"], "summary changed")
    print(b, len(rows), "finite menu bounds checked")


def activity(root, pairs):
    d = root / "activity"
    meta = read(d / "sample.json")
    rows = d / "activity.csv"
    with rows.open(encoding="utf8") as fp:
        records = list(csv.DictReader(fp))
    j = pairs[meta["board"]][1]["audit/" + meta["job"]]["result"]
    check(
        meta["input"] == j["input"]
        and meta["sha256"] == digest(rows)
        and len(records) == meta["samples"] == meta["requested"] == 90
        and float(records[-1]["offset_s"]) < meta["seconds"] < j["train_s"],
        "activity window",
    )
    check(
        all(
            0 <= float(q[f]) <= 100
            for f in ("gpu_pct", "memory_active_pct")
            for q in records
        ),
        "utilization units",
    )
    print("Post-selection utilization samples", len(records))


def main(root, capacity=False, headroom=False):
    if root.resolve() == (HERE / "results").resolve():
        measurements = read(HERE / "results-index.json")
        check(inventory(root) == measurements, "missing or modified P1 data")
        print("Checked", len(measurements), "measured and derived files")
    pairs = verify(root / "evidence")
    activity(root, pairs)
    temp = ROOT / "target"
    temp.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=temp) as folder:
        out = Path(folder)
        if capacity:
            from capacity import derive as census

            census(root / "evidence", out / "capacity")
            equal_trees(out / "capacity", root / "capacity")
            print("Both price lattices and stack-depth comparisons match")
        if (root / "planning").exists():
            from capacity import check_scenarios, scenarios

            check_scenarios(root, out / "budgets.csv")
            if headroom:
                scenarios(root / "evidence", out / "planning")
                equal_trees(out / "planning", root / "planning")
        elif headroom:
            raise ValueError("planning data missing")
        derive(pairs, out / "tables")
        figures(out / "tables", out / "figures")
        for name in ("tables", "figures"):
            equal_trees(out / name, root / name)
        for b in (DEV, HOLDOUT):
            explanations(root, b, *pairs[b])
            finite(root, b, *pairs[b])
            from response_shift import check_shifts
            from walk import check_walk

            shifts = read(root / "responses" / (b + ".json"))
            safe_json(shifts)
            check(shifts["board"] == b, "response board")
            check_shifts(shifts, pairs[b][1])

            log = read(root / "walk" / (b + ".json"))
            safe_json(log)
            check(log["board"] == b, "walk board")
            check_walk(log, pairs[b][1]["adaptive/final"]["result"])
            exp = read(root / "explain" / (b + ".json"))["arms"]["adaptive"]
            for action in exp["branches"]:
                token = str(action["cbb"]) if action["cbb"] else "x"
                close(
                    action["pct"], 100 * log["nodes"]["x"]["frequencies"][token], 1e-7
                )
        if (root / "donors").exists():
            from sensitivity import summarize as donor_sensitivity

            donor_sensitivity(root / "donors", root / "evidence", out / "donors.csv")
            check(
                (out / "donors.csv").read_bytes()
                == (root / "donors/comparison.csv").read_bytes(),
                "joint opponent sensitivity changed",
            )
        if (root / "wide").exists():
            from wide import derive as paired

            baseline = pairs[DEV][1]["fixed/final"]
            paired(root / "wide/evidence", out / "wide", baseline)
            equal_trees(out / "wide", root / "wide/tables")
        if (root / "device").exists():
            from device_probe import derive as diagnostics

            baseline = pairs[DEV][1]["fixed/final"]["receipt"]
            diagnostics(root / "device/evidence", out / "device", baseline)
            if (root / "device/previous").exists():
                from device_probe import previous

                previous(root / "device/previous", root / "device/evidence")
            equal_trees(out / "device", root / "device/tables")
        if (root / "wide_device").exists():
            from wide_probe import verify as paired_probes

            paired_probes(
                root / "wide_device/evidence",
                out / "wide_device",
                pairs[DEV][1]["fixed/final"]["receipt"],
                root / "wide/evidence",
                root / "device",
            )
            equal_trees(out / "wide_device", root / "wide_device/tables")
        if (root / "transfer").exists():
            from transfer_evidence import reproduce

            reproduce(root / "evidence", root / "transfer/evidence", out / "transfer")
            equal_trees(out / "transfer", root / "transfer/tables")
        if (root / "fast").exists():
            from fast_evidence import derive as short_report

            short_report(
                root / "fast/evidence", root / "transfer/evidence", out / "fast"
            )
            equal_trees(out / "fast", root / "fast/tables")
        if (root / "prefix").exists():
            from prefix import derive as prefix_report

            prefix_report(
                root / "prefix/evidence",
                root / "transfer/evidence",
                root / "fast/evidence",
                out / "prefix",
            )
            equal_trees(out / "prefix", root / "prefix/tables")
    print(
        "Report tables, sample profiles, SVGs, branch probabilities and bounds agree."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", nargs="?", type=Path, default=HERE / "results")
    p.add_argument(
        "--capacity", action="store_true", help="regenerate the full lattice"
    )
    p.add_argument(
        "--headroom", action="store_true", help="rebuild all six memory histograms"
    )
    args = p.parse_args()
    main(args.results, args.capacity, args.headroom)
