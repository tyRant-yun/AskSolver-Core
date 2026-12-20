"""Recompute ART8 coverage from the public evidence or eight local GPU receipts."""
import argparse
import json
import math
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from fixture import HERE, KEYS, PACK_SHA, baseline, configuration, read_pack, require

GAMES = json.loads((HERE / "games.json").read_text("utf8"))
FEATURES = ["river", "compact", "iso"]
MAX_ERROR_BB = .0002


def check_pack(path):
    """Optional, no CUDA runtime. Detect drift even if node counts are unchanged."""
    from backend import layout

    pack = read_pack(path)
    for key in KEYS:
        g, t, stats = configuration(key, pack)
        layout(g, t, stats, SimpleNamespace(iso=True, compact=True))
        stats["pot"] = g.pot
        require(all(stats[k] == v for k, v in GAMES[key].items()), key + " layout drift")


def quality(row, pot):
    ev, br = row["ev"], row["br"]
    require(len(ev) == len(br) == 2 and -.0005 <= -sum(ev) <= 3.0005, "invalid raked EV")
    gains = [b - e for b, e in zip(br, ev)]
    gap = sum(gains) * 5000 / pot
    require(min(gains) >= -.0005 and math.isfinite(gap) and gap >= -1e-5 and
            abs(gap - row["half"]) < 1e-9, "invalid best response")
    return row["half"]


def verify(key, r, old):
    game = GAMES[key]
    require(r["spot"] == key and r["format"] == "riverline-art8/1" and
            r["pack_sha256"] == PACK_SHA and r["reference_s"] == float(old["art_s"]) and
            r["features"] == FEATURES and r["algorithm"] == "alternating-dcfr-1.5-0-3" and
            r["storage"] == "alternating-dcfr-1.5-0-3-f32-packed-e6m9-weyl/1" and
            all(r[k] == v for k, v in game.items() if k != "pot"), key + " identity")
    verify_measurement(key, r)


def verify_measurement(key, r):
    """Shared ART8 stop, residency and replay checks after variant identity checks."""
    game = GAMES[key]
    status = r["status"]
    require(status in ("passed", "limit", "timeout", "VRAM", "error"), key + " not scored")
    require(status == "passed" or ("seconds" not in r and "ratio" not in r), "spurious score")
    curve = r["curve"]
    previous, hit = 0, False
    for i, step in enumerate(curve, 1):
        require(i <= 64 and step["it"] == 25 * i and not hit and
                previous < step["solve"] <= 900, key + " invalid checkpoint")
        previous = step["solve"]
        hit = quality(step, game["pot"]) <= .05
    if status in ("error", "timeout", "VRAM"):
        if status == "VRAM":
            require(not curve and r["budget_bytes"] < r["plan_bytes"], "invalid refusal")
        return
    require(hit == (status == "passed") and (hit or len(curve) == 64), key + " incorrect stop")
    m = r["memory"]
    require(m["resident_samples"] > 0 and m["local_floor"] >= r["owned"] > 0 and
            r["owned"] <= r["plan_bytes"] <= r["budget_bytes"], "residency or estimate")
    audit = r["audit"]
    gap = quality(audit, game["pot"])
    err = max(abs(x - y) for k in ("ev", "br") for x, y in zip(audit[k], curve[-1][k]))
    require(err <= MAX_ERROR_BB and abs(err - audit["max_error_bb"]) < 1e-12, key + " replay")
    if hit:
        require(gap <= .05 and previous == r["seconds"] and
                abs(previous / r["reference_s"] - r["ratio"]) < 1e-10, key + " score")


def public(row):
    """Whitelist observations. No raw strategies, ranges, paths or error strings."""
    keys = ("spot format features algorithm storage status game_sha256 pack_sha256 reference_s "
            "groups state_bytes plan_bytes budget_bytes gpu driver_api showdown_sha256 "
            "packed_sha256 iso_sha256 seconds ratio audit").split()
    out = {k: row[k] for k in keys if k in row}
    out["build"] = {k: row["build"][k] for k in ("source_sha256", "commit", "python")}
    if "memory" in row:
        out["memory"] = {k: row["memory"][k] for k in ("local_peak", "local_floor", "resident_samples")}
    if "final" in row:
        out["owned"] = row["final"]["owned"]
    out["curve"] = [{k: c[k] for k in ("it", "solve", "ev", "br", "half")} for c in row["curve"]]
    return out


def check(rows):
    old = baseline()
    require(tuple(rows) == tuple(GAMES) == KEYS, "incomplete ART8 series")
    common, passed = [], 0
    for key, r in rows.items():
        require(r["build"] == rows[KEYS[0]]["build"] and r.get("gpu") == rows[KEYS[0]].get("gpu"),
                "mixed environments")
        verify(key, r, old[key])
        if r["status"] != "passed":
            print(key, r["status"])
            continue
        passed += 1
        if old[key]["status"] == "passed":
            common.append(float(old[key]["solve_s"]) / r["seconds"])
        print(f'{key} {len(r["curve"]) * 25} rounds, {r["seconds"]:.3f}s, '
              f'{r["ratio"]:.2f}x reference, replay {r["audit"]["half"]:.6f}%')
    print(f"ART8 {passed}/8 passed")
    if common:
        print(f"Median paired speedup over prior run ({len(common)} pairs) {median(common):.3f}x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, help="also reconstruct the games from a pinned ZIP")
    parser.add_argument("--run", type=Path, help="check a new G1 series with --audit")
    parser.add_argument("--write", type=Path, help="export verified public evidence to a new file")
    args = parser.parse_args()
    if args.pack:
        check_pack(args.pack)
    if args.run:
        rows = {k: public(json.loads((args.run / (k + ".json")).read_text("utf8"))) for k in KEYS}
    else:
        rows = json.loads((HERE / "results.json").read_text("utf8"))
    check(rows)
    if args.write:
        with args.write.open("x", encoding="utf8", newline="\n") as fp:
            for i, (key, row) in enumerate(rows.items()):
                fp.write(("{\n" if not i else ",\n") + f'  "{key}": ' + json.dumps(row))
            fp.write("\n}\n")
