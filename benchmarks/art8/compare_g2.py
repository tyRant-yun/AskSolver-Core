"""Review the two G2 cases independently of the frozen eight-case G1 series."""
import argparse
import json
from pathlib import Path

from fixture import HERE, require
from verify import FEATURES, GAMES, public, quality, verify_measurement

SPOTS = ("3BP1", "BIG2")
PROBES = {
    "control": [],
    "batch": ["graph"],
    "fused": ["graph", "fusion"],
    "quartic": ["graph", "fusion", "g2_dcfr"],
}
SCORES = {
    "gamma4": PROBES["quartic"],
    "pruned": ["graph", "fusion", "prune", "g2_dcfr"],
}


def collect(folder, variants=PROBES | SCORES, extra_fields=()):
    evidence = {}
    for variant in variants:
        rows = {}
        for key in SPOTS:
            raw = json.loads((folder / variant / (key + ".json")).read_text("utf8"))
            row = public(raw)
            for field in ("train_jobs", "trunk_sha256", "fusion_sha256", "showdown_batch_rows",
                          *extra_fields):
                if field in raw:
                    row[field] = raw[field]
            rows[key] = row
        evidence[variant] = rows
    return evidence


def values(r):
    return [(s["it"], s["ev"], s["br"], s["half"]) for s in r["curve"]]


def check(evidence):
    g1 = json.loads((HERE / "results.json").read_text("utf8"))
    modes = PROBES | SCORES
    require(evidence.keys() == modes.keys(), "incomplete G2 comparison")
    for name, flags in modes.items():
        rows = evidence[name]
        require(set(rows) == set(SPOTS), "expected both G2 cases")
        require(rows[SPOTS[0]]["build"] == rows[SPOTS[1]]["build"], "mixed build")
        for key, row in rows.items():
            reference = g1[key]
            identity = ("format", "spot", "game_sha256", "pack_sha256", "reference_s", "groups",
                        "state_bytes", "plan_bytes", "showdown_sha256", "iso_sha256", "gpu")
            require(all(row[k] == reference[k] for k in identity), key + " input or hardware drift")
            quartic = "g2_dcfr" in flags
            schedule = "alternating-dcfr-1.5-0-" + ("4" if quartic else "3")
            require(row["features"] == FEATURES + flags and row["algorithm"] == schedule
                    and row["storage"] == schedule + "-f32-packed-e6m9-weyl/1", name + " variant")
            weights = evidence["quartic" if quartic else "control"][key]
            require(row["packed_sha256"] == weights["packed_sha256"], "update image drift")
            if quartic:
                require(row["trunk_sha256"] == weights["trunk_sha256"] and
                        row["packed_sha256"] != reference["packed_sha256"] and
                        row["trunk_sha256"] != evidence["fused"][key]["trunk_sha256"],
                        "missing schedule change")
            else:
                require(row["packed_sha256"] == reference["packed_sha256"], "G1 image drift")
            if "fusion" in flags:
                require(len(row["fusion_sha256"]) == 64, "missing fusion image")
            if "graph" in flags:
                require(row["showdown_batch_rows"] == 40960 and
                        row["train_jobs"] < evidence["control"][key]["train_jobs"], "graph drift")
            if name in PROBES:
                require(row["status"] == "probe" and "seconds" not in row and
                        len(row["curve"]) == 1 and row["curve"][0]["it"] == 25, "invalid probe")
                quality(row["curve"][0], GAMES[key]["pot"])
                control = evidence["gamma4"][key] if quartic else reference
                require(values(row) == values(control)[:1], key + " fixed-round discrepancy")
                continue
            require(row["status"] == "passed", name + " did not pass")
            verify_measurement(key, row)
            if name == "pruned":
                require(values(row) == values(evidence["gamma4"][key]), key + " prune drift")
                require(row["train_jobs"] < evidence["gamma4"][key]["train_jobs"],
                        key + " no own-reach jobs removed")
            print(f'{key} {name} {row["curve"][-1]["it"]} rounds, {row["seconds"]:.3f}s, '
                  f'{reference["seconds"] / row["seconds"]:.3f}x G1, '
                  f'CPU {row["audit"]["half"]:.6f}%')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="local experiment root containing all variants")
    parser.add_argument("--write", type=Path, help="save verified observations in a fresh file")
    args = parser.parse_args()
    data = collect(args.root) if args.root else json.loads((HERE / "g2.json").read_text("utf8"))
    check(data)
    if args.write:
        with args.write.open("x", encoding="utf8", newline="\n") as fp:
            json.dump(data, fp, allow_nan=False, indent=2)
            fp.write("\n")
