"""Validate G5's three development inputs, with optional published comparisons."""
import argparse
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from compare_g2 import values
from fixture import HERE, read_pack, require
from verify import GAMES, public, quality, verify_measurement

SPOTS = ("3BP1", "BIG2", "SRP1")
RIVER, REACH, CONV = "g5_river", "g5_reach", "g5_conv"
MODES = dict(control=[], river=[RIVER], reach=[REACH], conv=[REACH, CONV],
             engineering=[REACH], score=[REACH, CONV], reach_late=[REACH], control_late=[])
FIELDS = ("train_jobs trunk_sha256 fusion_sha256 showdown_batch_rows terminal_fold_sha256 "
          "update_sha256 river_lookup_bytes_saved river_prefix_slots river_prefix_slots_g4 "
          "river_prefix_extra_bytes").split()


def collect(root):
    data = {}
    for name in MODES:
        data[name] = {}
        for key in SPOTS:
            raw = json.loads((root / name / (key + ".json")).read_text("utf8"))
            data[name][key] = public(raw) | {k: raw[k] for k in FIELDS if k in raw}
    return data


def check(data, g4):
    require(data.keys() == MODES.keys(), "missing G5 variant")
    for name, flags in MODES.items():
        rows = data[name]
        require(tuple(rows) == SPOTS, "expected three G5 cases")
        for key, row in rows.items():
            ref = g4[key]
            fixed = ("format", "spot", "game_sha256", "pack_sha256", "reference_s", "groups",
                     "state_bytes", "plan_bytes", "gpu", "driver_api", "iso_sha256",
                     "terminal_fold_sha256", "fusion_sha256", "showdown_batch_rows")
            require(all(row[k] == ref[k] for k in fixed) and
                    row["build"] == rows[SPOTS[0]]["build"], key + " input or build drift")
            schedule = ("alternating-dcfr-tplust2div16-0-t8-over-tplus256pow4"
                        if CONV in flags else ref["algorithm"])
            require(row["features"] == ref["features"] + flags and row["algorithm"] == schedule
                    and row["storage"] == schedule + "-f32-packed-e6m9-weyl/1", name + " mode")
            for field, flag in (("showdown_sha256", RIVER), ("update_sha256", REACH),
                                ("trunk_sha256", CONV), ("packed_sha256", CONV)):
                require((row[field] != ref[field]) == (flag in flags), name + " " + field)
            if RIVER in flags:
                require(0 < row["river_prefix_slots"] < row["river_prefix_slots_g4"] and
                        row["river_prefix_extra_bytes"] + row["river_lookup_bytes_saved"] ==
                        ref["river_lookup_bytes_saved"], "river layout")
            jobs = data["reach"][key]["train_jobs"] if REACH in flags else ref["train_jobs"]
            require(row["train_jobs"] == jobs and (jobs < ref["train_jobs"]) == (REACH in flags),
                    key + " unexpected graph")
            if name in ("engineering", "score"):
                probe = data["conv" if CONV in flags else "reach"][key]
                require(row["build"]["source_sha256"] == probe["build"]["source_sha256"] and
                        all(row[k] == probe[k] for k in ("update_sha256", "trunk_sha256", "packed_sha256"))
                        and values(row)[:len(probe["curve"])] == values(probe), key + " probe mismatch")
                verify_measurement(key, row)
                require(row["status"] == "passed", key + " did not reach target")
                if CONV not in flags:
                    require(values(row) == values(ref), key + " changed under reach redirection")
                print(f'{name} {key} {row["curve"][-1]["it"]} rounds, {row["seconds"]:.3f}s, '
                      f'{ref["seconds"] / row["seconds"]:.3f}x G4, CPU {row["audit"]["half"]:.6f}%')
                continue
            count = 4 if CONV in flags else 1
            require(row["status"] == "probe" and "seconds" not in row and "ratio" not in row and
                    len(row["curve"]) == count, name + " invalid probe")
            previous = 0
            for i, step in enumerate(row["curve"], 1):
                require(step["it"] == i * 25 and previous < step["solve"] <= 900, name + " timing")
                previous = step["solve"]
                quality(step, GAMES[key]["pot"])
            if CONV not in flags:
                require(values(row) == values(ref)[:count], name + " EV or BR changed")


def compare_pack(path, rows):
    # Validate the immutable ZIP before reading the additional vendor series.
    games = read_pack(path)
    with ZipFile(path) as z:
        published = json.loads(z.read("artgto-open-benchmark/published-results.json"))
    print(f'ART/GTO ({len(rows)}) {median(r["ratio"] for r in rows.values()):.3f}x')
    for name, field in (("ART/GTO", "ours"), ("TexasSolver GPU", "rival")):
        rounds, times = [], []
        for key, row in rows.items():
            ref = games[key][1][field]
            relative = row["curve"][-1]["it"] / ref["iterations"]
            rounds.append(relative)
            times.append(row["seconds"] / ref["solve_s"] / relative)
        print(f'{name} rounds {median(rounds):.3f}x, time/round {median(times):.3f}x')
    for solver in published["solvers"].values():
        ratios = []
        for key, r in rows.items():
            if key in solver["results"]:
                rival = solver["results"][key]["rival"]
                lo = rival["solve_s"]
                hi = rival.get("solve_s_hi") or lo
                ratios.append((r["seconds"] / hi, r["seconds"] / lo))
        if ratios:
            low, high = map(median, zip(*ratios))
            print(f'{solver["name"]} ({len(ratios)}) {low:.3f}..{high:.3f}x')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="directory containing the probe and scored runs")
    parser.add_argument("--write", type=Path, help="save public observations to a fresh file")
    parser.add_argument("--pack", type=Path, help="show median Riverline / published time by solver")
    args = parser.parse_args()
    data = collect(args.root) if args.root else json.loads((HERE / "g5.json").read_text("utf8"))
    g4 = json.loads((HERE / "g4.json").read_text("utf8"))["full"]
    check(data, g4)
    if args.pack:
        print("G4, eight inputs")
        compare_pack(args.pack, g4)
        for name in ("engineering", "score"):
            print(f"G5 {name}, three development inputs")
            compare_pack(args.pack, data[name])
    if args.write:
        with args.write.open("x", encoding="utf8", newline="\n") as fp:
            json.dump(data, fp, allow_nan=False, indent=2)
            fp.write("\n")
