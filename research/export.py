"""Rebuild only the allowlisted W5/W6 aggregates from an operator's local runs."""
import argparse
import json
from pathlib import Path


def read(folder, name):
    return json.loads((folder / f"{name}.json").read_bytes())


def take(data, keys):
    return {key: data[key] for key in keys.split()}


VALUES = "bb_ev sb_ev bb_br sb_br half_pct"


def run(folder):
    t = read(folder, "tts")
    receipt = read(folder, "receipt")
    audit = read(folder, "audit")
    query = read(folder, "root")
    if not query["ok"] or query["manifestSha256"] != receipt["manifestSha256"]:
        raise ValueError("unbound root query")
    row = take(t, "algorithm kernel input_sha256 strategy rounds stop target_pct passed "
                  "train_s solve_s query_s tts_s half_pct")
    row["audit"] = take(audit, VALUES)
    row["root_rows"] = len(query["page"]["rows"])
    row["curve"] = [take(c, "rounds train_s " + VALUES) for c in receipt["schedule"]["curve"]]
    return row


def extract(root):
    stage = root / "W6"
    dense = {label: run(root / "W5/dense" / f"Qs9s4h-{label}") for label in ("A1", "B1")}
    diag = read(stage / "W6-DIAG/final-run", "flop")
    if diag != read(stage / "review-diag/run", "flop") or not diag["audit_matches_w5"]:
        raise ValueError("diagnostic replay changed")
    node = diag["nodes"]["1"]
    if (node["seat"], node["path"][0]["kind"], node["actions"][2]["to_cbb"]) != (1, "check", 1500):
        raise ValueError("unexpected branch")
    branch = []
    for t, data in diag["frames"].items():
        entry = {"rounds": int(t)}
        for key in ("current", "average"):
            entry[key] = take(data[key]["1"], "node_mass action_mass")
        branch.append(entry)
    graph = read(stage / "graph32", "summary")
    trials = []
    for row in graph["rows"]:
        result = take(row, "label chunk rounds graph_launches train_s input_sha image_sha")
        result["state"] = take(row["state"], "avg reg")
        result["quality"] = take(row["quality"], VALUES)
        trials.append(result)
    pairs = {board: {"control": run(stage / f"{board}-B1"), "dynamic": run(stage / name)}
             for board, name in (("Qs9s4h", "q-dynamic"), ("8h7d2c", "low-dynamic"))}
    return {"w5": {"dense": dense}, "w6": {"branch": branch, "graph": trials, "pairs": pairs}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    data = extract(args.source)
    args.destination.mkdir(parents=True, exist_ok=False)
    for key, payload in data.items():
        with (args.destination / f"{key}.json").open("x", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, indent=2, allow_nan=False)
            f.write("\n")
