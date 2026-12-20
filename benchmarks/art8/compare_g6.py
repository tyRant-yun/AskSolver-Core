"""Check fixed-work comparisons separately from the three G6 scored solves."""
import argparse
import json
from pathlib import Path
from statistics import geometric_mean
from types import SimpleNamespace

from compare_g2 import values
from compare_g5 import SPOTS
from fixture import HERE, read_pack, require
from g6_timing import ORDER, compare
from verify import GAMES, MAX_ERROR_BB, public, quality, verify_measurement

RIVER, CACHE, ALIGN, FP32 = "g6_river", "g6_mem", "g6_align", "g6_fp32"
# TexasSolver GPU 0.3.0 in the pinned ART/GTO 2026-12-17 results.
TEXAS = {"3BP1": 46.2, "BIG2": 118.8, "SRP1": 166.1}
SCREENS = dict(baseline=None, cache=CACHE, aligned=ALIGN, fp32=FP32)
PAIRS = {"paired": (RIVER, SPOTS), "precision": (FP32, ("3BP1",)), "final_pair": (RIVER, SPOTS)}
EXTRA = ("train_jobs trunk_sha256 fusion_sha256 update_sha256 terminal_fold_sha256 "
         "discount_sha256 discount_extra_bytes aligned_extra_bytes aligned_cells "
         "trunk_cells packed_cells elapsed").split()


def modes():
    for group, flag in SCREENS.items():
        yield group, flag, SPOTS
    for group, (flag, spots) in PAIRS.items():
        for arm in ORDER:
            yield group + "/" + arm, flag if arm.startswith("b") else None, spots
    yield "score", RIVER, SPOTS


def collect(root):
    data = {}
    for group, _, spots in modes():
        data[group] = {}
        for key in spots:
            raw = json.loads((root / group / (key + ".json")).read_text("utf8"))
            data[group][key] = public(raw) | {k: raw[k] for k in EXTRA if k in raw}
    return data


def check_layout(row, ref, flag):
    extra = 0
    if flag == FP32:
        expected = 8 * (row["trunk_cells"] + row["packed_cells"])
        extra = expected - ref["state_bytes"]
        require(extra > 0 and row["storage"] == "fp32", "wrong FP32 plan")
    else:
        require(row["storage"] == ref["storage"], "unexpected precision")
        if flag == ALIGN:
            extra = row["aligned_extra_bytes"]
            require(extra > 0 and row["aligned_cells"] % 16 == 0 and
                    row["state_bytes"] == 8 * row["trunk_cells"] + 4 * row["aligned_cells"],
                    "incorrect padded layout")
    require(row["state_bytes"] == ref["state_bytes"] + extra, "incorrect state size")
    if flag == CACHE:
        require(row["discount_extra_bytes"] == 1600 * 8 + 4 and
                len(row["discount_sha256"]) == 64, "counter/table allocation")
        extra += row["discount_extra_bytes"]
    require(row["plan_bytes"] == ref["plan_bytes"] + extra, "preflight drift")
    if "owned" in row:
        require(row["owned"] == ref["owned"] + extra, "device allocation drift")


def check_probe(key, row):
    require(row["status"] == "probe" and "seconds" not in row and "ratio" not in row and
            len(row["curve"]) == 1 and row["curve"][0]["it"] == 25 and
            0 < row["elapsed"] == row["curve"][0]["solve"] <= 900, "invalid probe")
    step = row["curve"][0]
    quality(step, GAMES[key]["pot"])
    if "audit" in row:
        audit = row["audit"]
        quality(audit, GAMES[key]["pot"])
        err = max(abs(x-y) for k in ("ev", "br") for x, y in zip(audit[k], step[k]))
        require(err <= MAX_ERROR_BB and abs(err-audit["max_error_bb"]) < 1e-12, "probe replay")


def check(data):
    g5 = json.loads((HERE / "g5.json").read_text("utf8"))["engineering"]
    require(set(data) == {name for name, _, _ in modes()}, "unexpected G6 variants")
    for group, flag, spots in modes():
        rows = data[group]
        require(tuple(rows) == spots, group + " coverage")
        for key, r in rows.items():
            ref = g5[key]
            fields = ("format", "spot", "pack_sha256", "game_sha256", "groups",
                      "algorithm", "gpu", "driver_api", "reference_s")
            features = [k for k in ref["features"] if flag != FP32 or k != "compact"]
            require(r["build"] == rows[spots[0]]["build"] and
                    all(r[k] == ref[k] for k in fields) and
                    r["features"] == features + ([flag] if flag else []), group + " identity")
            check_layout(r, ref, flag)
            if r["status"] == "VRAM":
                require(flag == FP32, key + " unexpected refusal")
                verify_measurement(key, r)
                print(key, "FP32 refused before training")
                continue
            for field, changed in (("showdown_sha256", flag == RIVER),
                                   ("packed_sha256", flag == FP32), ("fusion_sha256", flag == FP32),
                                   ("update_sha256", flag in (CACHE, FP32))):
                require((r[field] != ref[field]) == changed, group + " " + field)
            require(all(r[k] == ref[k] for k in ("terminal_fold_sha256", "iso_sha256",
                                                   "trunk_sha256", "train_jobs")), "graph drift")
            if group == "score":
                probe = data["final_pair/b1"][key]
                require(r["build"] == probe["build"] and r["showdown_sha256"] == probe["showdown_sha256"]
                        and values(r)[:1] == values(probe), "mixed training builds")
                verify_measurement(key, r)
                require(r["status"] == "passed", key + " did not reach target")
                print(f'{key} {r["curve"][-1]["it"]} rounds, {r["seconds"]:.3f}s, '
                      f'{r["seconds"]/TEXAS[key]:.3f}x TexasSolver GPU, '
                      f'CPU {r["audit"]["half"]:.6f}%')
                continue
            check_probe(key, r)
            if group in ("aligned", "fp32"):
                require("audit" in r, key + " missing memory probe replay")
            if flag not in (RIVER, FP32):
                require(values(r) == values(ref)[:1], group + " changed EV or BR")
    for group, (flag, spots) in PAIRS.items():
        ratios = []
        for key in spots:
            rows = {arm: data[group + "/" + arm][key] for arm in ORDER}
            require(values(rows["b1"]) == values(rows["b2"]), key + " candidate drift")
            stats = compare(rows, SimpleNamespace(candidate=[flag], probe=25), key)
            ratios.append(stats["geomean_a_over_b"])
            print(f'{group} {key} A/B {ratios[-1]:.3f}x, A2/A1 {stats["a2_over_a1"]:.3f}, '
                  f'B2/B1 {stats["b2_over_b1"]:.3f}')
        print(f'{group} geometric mean {geometric_mean(ratios):.3f}x')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="raw campaign directory")
    parser.add_argument("--pack", type=Path, help="also check published times in the original ZIP")
    parser.add_argument("--write", type=Path, help="publish a new, whitelisted file")
    args = parser.parse_args()
    data = collect(args.root) if args.root else json.loads((HERE / "g6.json").read_text("utf8"))
    check(data)
    if args.pack:
        games = read_pack(args.pack)
        require(all(games[key][1]["rival"]["solve_s"] == TEXAS[key] for key in SPOTS),
                "TexasSolver GPU reference changed")
    if args.write:
        with args.write.open("x", encoding="utf8", newline="\n") as fp:
            json.dump(data, fp, allow_nan=False, indent=2)
            fp.write("\n")
