"""Verify the G4 probes separately from the one-build, eight-game score."""
import argparse
import json
from pathlib import Path
from statistics import median

from compare_g2 import SPOTS, collect, values
from fixture import HERE, KEYS, PACK_SHA, baseline, require
from verify import GAMES, public, quality, verify_measurement

RIVER, UPDATE, SCHEDULE = "g4_river", "g4_update", "g4_schedule"
ALL = [RIVER, UPDATE, SCHEDULE]
PROBES = dict(control=[], tables=[RIVER], fusion=[RIVER, UPDATE],
              schedule=[SCHEDULE], combined=ALL, without_tables=[UPDATE, SCHEDULE])
EXTRA = ("terminal_fold_sha256", "river_lookup_bytes_saved", "update_sha256")
SHARED = ("packed_sha256", "trunk_sha256", "update_sha256", "fusion_sha256",
          "terminal_fold_sha256")


def read_runs(root):
    probes = collect(root, PROBES, EXTRA)
    full = {}
    for key in KEYS:
        raw = json.loads((root / "full" / (key + ".json")).read_text("utf8"))
        row = public(raw)
        for field in (*EXTRA, "train_jobs", "trunk_sha256", "fusion_sha256", "showdown_batch_rows"):
            if field in raw:
                row[field] = raw[field]
        full[key] = row
    return dict(probes=probes, full=full)


def check(data):
    g1 = json.loads((HERE / "results.json").read_text("utf8"))
    g3 = json.loads((HERE / "g3.json").read_text("utf8"))["engineering"]
    vendor = baseline()
    probes, full = data["probes"], data["full"]
    require(probes.keys() == PROBES.keys() and tuple(full) == KEYS, "incomplete G4")
    base = g3[SPOTS[0]]
    driver = probes["control"][SPOTS[0]]["driver_api"]
    passed = []
    for name, flags in {**PROBES, "full": ALL}.items():
        score = name == "full"
        rows = full if score else probes[name]
        require(tuple(rows) == (KEYS if score else SPOTS), name + " cases")
        dynamic = SCHEDULE in flags
        count = 4 if dynamic else 1
        build = next(iter(rows.values()))["build"]
        algorithm = "alternating-dcfr-1.5-0-t8-over-tplus256pow4" if dynamic else base["algorithm"]
        for key, row in rows.items():
            game = GAMES[key]
            require(row["spot"] == key and row["format"] == base["format"] and
                    row["pack_sha256"] == PACK_SHA and row["reference_s"] == float(vendor[key]["art_s"])
                    and all(row[k] == v for k, v in game.items() if k != "pot"), key + " input drift")
            require(row["build"] == build and
                    row["features"] == base["features"] + flags and row["algorithm"] == algorithm and
                    row["storage"] == algorithm + "-f32-packed-e6m9-weyl/1", name + " variant drift")
            if score:
                verify_measurement(key, row)
                if row["status"] not in ("passed", "limit"):
                    print(key, row["status"])
                    continue
            require(row["gpu"] == g1[key]["gpu"] and row["driver_api"] == driver and
                    row.get("iso_sha256") == g1[key].get("iso_sha256") and
                    row["showdown_batch_rows"] == 40960, key + " device or layout drift")
            require((row.get("river_lookup_bytes_saved", 0) > 0) == (RIVER in flags) and
                    (len(row.get("update_sha256", "")) == 64) == (UPDATE in flags),
                    name + " missing G4 change")
            if key in SPOTS:
                ref = g3[key]
                require((row["train_jobs"] < ref["train_jobs"] if UPDATE in flags else
                         row["train_jobs"] == ref["train_jobs"]), key + " graph drift")
                for image in ("trunk_sha256", "packed_sha256"):
                    require((row[image] != ref[image]) == dynamic, image + " schedule drift")
                river = probes["tables"][key] if RIVER in flags else ref
                require(row["showdown_sha256"] == river["showdown_sha256"] and
                        (row["showdown_sha256"] != ref["showdown_sha256"]) == (RIVER in flags),
                        key + " river image drift")
                anchor = probes["schedule"][key] if dynamic else ref
                require(values(row)[:count] == values(anchor)[:count], key + " EV/BR drift")
            if not score:
                require(row["status"] == "probe" and "seconds" not in row and "ratio" not in row and
                        len(row["curve"]) == count, name + " invalid probe")
                previous = 0
                for i, step in enumerate(row["curve"], 1):
                    require(step["it"] == 25 * i and previous < step["solve"] <= 900, "probe timing")
                    previous = step["solve"]
                    quality(step, game["pot"])
                continue
            require(all(row[k] == probes["combined"][SPOTS[0]][k] for k in SHARED),
                    key + " training images changed")
            if row["status"] != "passed":
                print(key, row["status"])
                continue
            passed.append(key)
            print(f'{key} {row["curve"][-1]["it"]} rounds, {row["seconds"]:.3f}s, '
                  f'{g1[key]["seconds"] / row["seconds"]:.3f}x G1, '
                  f'{row["ratio"]:.3f}x ART time, CPU {row["audit"]["half"]:.6f}%')
    print(f'G4 {len(passed)}/8 passed')
    if len(passed) == len(KEYS):
        print(f'Median G1/G4 {median(g1[k]["seconds"] / full[k]["seconds"] for k in KEYS):.3f}x, '
              f'median G4/ART {median(full[k]["ratio"] for k in KEYS):.3f}x')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="directories for six probes and full")
    parser.add_argument("--write", type=Path, help="save checked, whitelisted evidence to a new file")
    args = parser.parse_args()
    data = read_runs(args.root) if args.root else json.loads((HERE / "g4.json").read_text("utf8"))
    check(data)
    if args.write:
        with args.write.open("x", encoding="utf8", newline="\n") as fp:
            json.dump(data, fp, allow_nan=False, indent=2)
            fp.write("\n")
