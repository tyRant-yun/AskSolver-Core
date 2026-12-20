"""Verify G3's two spot screens without changing the G1 or G2 reference sets."""
import argparse
import json
from pathlib import Path

from compare_g2 import SPOTS, collect, values
from fixture import HERE, require
from verify import GAMES, quality, verify_measurement

SCAN = ["g3_scan"]
DIRECT = SCAN + ["g3_terminal"]
DISCOUNT = DIRECT + ["g3_convergence"]
PROBES = {"reference": [], "scan_only": SCAN, "direct": DIRECT, "discount": DISCOUNT}
RUNS = {"score": DISCOUNT, "engineering": DIRECT}
FIELDS = ("terminal_aliases_per_group", "terminal_store_bytes_saved_per_round",
          "terminal_fold_sha256")


def check(data):
    g2 = json.loads((HERE / "g2.json").read_text("utf8"))["pruned"]
    names = PROBES | RUNS
    require(data.keys() == names.keys(), "missing G3 comparison")
    for name, flags in names.items():
        rows = data[name]
        require(set(rows) == set(SPOTS), "expected both G3 cases")
        require(rows[SPOTS[0]]["build"] == rows[SPOTS[1]]["build"], "mixed build")
        for key, row in rows.items():
            base = g2[key]
            fixed = ("format", "spot", "game_sha256", "pack_sha256", "reference_s", "groups",
                     "state_bytes", "plan_bytes", "iso_sha256", "gpu", "train_jobs",
                     "fusion_sha256", "showdown_batch_rows")
            require(all(row[field] == base[field] for field in fixed), key + " control drift")
            require(row["features"] == base["features"] + flags, name + " flag drift")
            changed = "g3_convergence" in flags
            schedule = "alternating-dcfr-1.5-neg1-4" if changed else base["algorithm"]
            require(row["algorithm"] == schedule and
                    row["storage"] == schedule + "-f32-packed-e6m9-weyl/1", "unexpected schedule")
            for field in ("packed_sha256", "trunk_sha256"):
                require((row[field] != base[field]) == changed, field + " schedule drift")
                if changed:
                    require(row[field] == data["discount"][key][field], field + " image drift")
            require((row["showdown_sha256"] != base["showdown_sha256"]) == bool(flags),
                    "showdown image drift")
            if "g3_terminal" in flags:
                direct = data["direct"][key]
                require(row["terminal_store_bytes_saved_per_round"] > 0 and
                        row["showdown_sha256"] != data["scan_only"][key]["showdown_sha256"] and
                        all(row[k] == direct[k] for k in (*FIELDS, "showdown_sha256")),
                        "terminal descriptors changed")
            if name in PROBES:
                require(row["status"] == "probe" and "seconds" not in row and
                        len(row["curve"]) == 1 and row["curve"][0]["it"] == 25, "invalid probe")
                quality(row["curve"][0], GAMES[key]["pot"])
                match = data["score"][key] if changed else base
                require(values(row) == values(match)[:1], key + " fixed-round discrepancy")
                continue
            verify_measurement(key, row)
            require(row["status"] == "passed", key + " did not pass")
            if not changed:
                require(values(row) == values(base), key + " engineering control differs from G2")
            require(values(row)[:1] == values(data["discount" if changed else "direct"][key]),
                    key + " kickoff mismatch")
            print(f'{name} {key} {row["curve"][-1]["it"]} rounds, {row["seconds"]:.3f}s, '
                  f'{base["seconds"] / row["seconds"]:.3f}x G2, CPU {row["audit"]["half"]:.6f}%')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="read the original run directories")
    parser.add_argument("--write", type=Path, help="export verified observations to a new file")
    args = parser.parse_args()
    data = (collect(args.root, PROBES | RUNS, FIELDS) if args.root else
            json.loads((HERE / "g3.json").read_text("utf8")))
    check(data)
    if args.write:
        with args.write.open("x", encoding="utf8", newline="\n") as fp:
            json.dump(data, fp, allow_nan=False, indent=2)
            fp.write("\n")
