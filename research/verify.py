"""Cross-check public W5 and W6 measurements against the frozen W4 panel."""
import json
import math
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
VALUES = ("bb_ev", "sb_ev", "bb_br", "sb_br")
DYNAMIC = "alternating-dcfr-1.5-0-shift128-2to5-f32/1"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value)


def quality(row):
    # EV and BR are in bb. The public panel uses a 20 bb pot.
    require(all(math.isfinite(row[k]) for k in VALUES), "non-finite value")
    require(abs(row["bb_ev"] + row["sb_ev"]) < 5e-4, "zero sum")
    pct = (row["bb_br"] + row["sb_br"]) * 50 / 20
    require(pct >= 0 and abs(row["half_pct"] - pct) < 1e-10, "quality")
    return pct


def check_run(row, reference, points, dynamic=False):
    for key in ("input_sha256", "kernel"):
        require(row[key] == reference[key], key)
    require(row["algorithm"] == (DYNAMIC if dynamic else reference["algorithm"]), "algorithm")
    require(digest(row["strategy"]), "strategy digest")
    if not dynamic:
        require(row["strategy"] == reference["strategy"], "control policy drift")
    curve = row["curve"]
    require(curve and [c["rounds"] for c in curve] == points[:len(curve)], "schedule")
    previous = 0
    for c in curve:
        require(previous < c["train_s"] < math.inf, "training clock")
        previous = c["train_s"]
        require((quality(c) <= 0.1) == (c is curve[-1]), "first qualifying checkpoint")
    audit = row["audit"]
    require(quality(audit) <= 0.1 and row["half_pct"] == audit["half_pct"] and
            abs(audit["bb_ev"] + audit["sb_ev"]) < 1e-7 and
            all(abs(audit[k] - curve[-1][k]) < 2e-4 for k in VALUES), "FP64 audit")
    require(row["passed"] is True and row["target_pct"] == 0.1 and
            row["rounds"] == curve[-1]["rounds"] and row["stop"] == "gpu-checkpoint-target",
            "stopping rule")
    require(previous == row["train_s"] <= row["solve_s"] and row["root_rows"] == 100 and
            row["query_s"] > 0 and -1e-6 <= row["tts_s"] - row["solve_s"] - row["query_s"] < .1,
            "query boundary")


def verify(w4, w5, w6):
    panels = {board: {r["label"]: r for r in rows} for board, rows in w4["panel"].items()}
    q = panels["Qs9s4h"]
    window = set(range(188, 230))
    for label in ("A1", "B1"):
        run = w5["dense"][label]
        check_run(run, q[label], sorted(window.union(w4["points"])))
        curve = {r["rounds"]: r for r in run["curve"]}
        for old in q[label]["curve"]:
            require(all(curve[old["rounds"]][k] == old[k] for k in VALUES), "W4 trace drift")
        low = min(window, key=lambda t: curve[t]["half_pct"])
        peak = max(window, key=lambda t: curve[t]["half_pct"])
        print(f'W5 {label}: minimum at {low}, peak at {peak} ({curve[peak]["half_pct"]:.5f}%)')
    require([r["rounds"] for r in w6["branch"]] == list(range(199, 207)), "branch window")
    for r in w6["branch"]:
        freq = []
        for k in ("current", "average"):
            mass, actions = r[k]["node_mass"], r[k]["action_mass"]
            require(0 < mass <= 1 and len(actions) == 3 and all(v >= 0 for v in actions)
                    and math.isclose(sum(actions), mass, abs_tol=1e-10), "branch mass")
            freq.append(100 * actions[2] / mass)
        print(f'W6 {r["rounds"]}: 75% bet, current {freq[0]:.3f}%, average {freq[1]:.3f}%')
    for board, panel in panels.items():
        pair = w6["pairs"][board]
        for key in ("control", "dynamic"):
            check_run(pair[key], panel["B1"], w4["points"], dynamic=key == "dynamic")
        print(f'{board}: {pair["control"]["tts_s"]:.2f} -> {pair["dynamic"]["tts_s"]:.2f} s')
    graph = w6["graph"]
    require([x["label"] for x in graph] == ["A1", "B1", "A2", "B2"], "graph order")
    for row in graph:
        count = 1 if row["label"].startswith("A") else 2
        require(row["input_sha"] == q["A1"]["input_sha256"] and row["image_sha"] == q["A1"]["kernel"]
                and row["rounds"] == 32 and row["chunk"] == count
                and row["graph_launches"] == 32 // count and 0 < row["train_s"] < math.inf,
                "fixed work")
        quality(row["quality"])
        require(row["quality"] == graph[0]["quality"] and row["state"] == graph[0]["state"] and
                all(digest(row["state"][k]) for k in ("avg", "reg")), "state or value mismatch")
    changes = [100 * (1 - graph[i+1]["train_s"]/graph[i]["train_s"]) for i in (0, 2)]
    print(f"Graph: {changes[0]:+.2f}%, {changes[1]:+.2f}%, both at least 1%: {min(changes)>=1}")


def load():
    return [json.loads(p.read_bytes()) for p in (
        HERE.parent / "benchmarks/tts/w4/results/measurements.json",
        HERE / "results/w5.json", HERE / "results/w6.json")]


if __name__ == "__main__":
    verify(*load())
