"""Offline V01 ABBA receipt check for Qs 9s 4h. No GPU or policy files."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import random
import sys

SIZING = Path(__file__).resolve().parents[1] / "sizing"
sys.path.insert(0, str(SIZING))
from menus import check, read  # noqa: E402
from telemetry import confirm  # noqa: E402

BOARD = ["Qs", "9s", "4h"]
NAMES = ("A1", "B1", "B2", "A2")
G = read(SIZING / "examples/8h7d2c.profile.json")
NODES, STATE = 1150908, 4038356256
FIELDS = ("bb_ev", "sb_ev", "bb_br", "sb_br")
# Frozen public differential, images and the V01 second-board launcher.
COMPARE = "7f7e68cfb28fb69fd4de48826ee3edaab1b77bb79a785aaf878c2f35d26733b1"
WORKER = "33e382c16a5576af5039fd0e1cf043cca39faacab7247b834addf272de857d7b"
PINS = {
    "proof": "31ecd40f2c3c37374d5833b9c94e6dad827b93ca21b4446c558e637ea8fc870b",
    "tile": "c92e34cab784f99478c8b55736dc517c5c4734c5010444b98eb55e47d5fbfe64",
    "showdown": "1eafa78f94d86c074e9ef474b8d16d68f152a9813145d561dc3002d096e4a802",
}


def expected_input():
    deck = [r + s for r in "23456789TJQKA" for s in "cdhs" if r + s not in BOARD]
    hands = [a + b for a, b in combinations(deck, 2)]
    random.Random(93).shuffle(hands)
    spec = dict(
        format="riverline-resident-flop/1", board=BOARD,
        ranges=[dict.fromkeys(hands[:671], 1.0), dict.fromkeys(hands[-451:], 1.0)],
        pot=2000, stack=9000, minBet=100, streetMenus=G["streetMenus"],
    )
    return (json.dumps(spec, indent=2) + "\n").encode()


def paired(values):
    a, b, c, d = values
    old, new = (a + d) / 2, (b + c) / 2
    return dict(old_s=old, new_s=new, saved_s=old - new,
                reduction_pct=100 * (1 - new / old),
                pair_pct=[100 * (1 - b / a), 100 * (1 - c / d)])


def valid_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(
        c in "0123456789abcdef" for c in value
    )


def policy(raw, banks, r, s, audit, row):
    hashes = banks["banks"]
    check(len(hashes) == 50 and all(map(valid_hash, hashes)), "bank hashes")
    key = sha256(bytes.fromhex("".join(hashes))).hexdigest()
    check(banks["format"] == "riverline-policy-digests/1"
          and key == banks["strategySha256"] == row["strategy"], "strategy")
    # Reconstruct worker.encode(manifest), preserving worker field order. This
    # binds input bytes, checkpoint values and all 50 hashes even after packing.
    summary = {k: v for k, v in r.items()
               if k not in ("protocol", "ok", "manifestSha256", "totalSeconds")}
    manifest = dict(format="riverline-resident-policy/1", outcome="complete",
                    input=raw.decode(), banks=hashes, summary=summary)
    blob = json.dumps(manifest, allow_nan=False, separators=(",", ":")).encode()
    check(sha256(blob).hexdigest() == r["manifestSha256"] == s["manifestSha256"]
          == banks["manifestSha256"], "archive manifest")
    check(STATE // 2 + len(blob) + 48 == s["archiveBytes"] == banks["bytes"]
          == audit["archive_bytes"], "archive size")
    return key


def payoffs(record):
    ev0, ev1, br0, br1 = values = tuple(record[k] for k in FIELDS)
    check(all(type(v) in (float, int) and math.isfinite(v) for v in values)
          and min(br0 - ev0, br1 - ev1) >= -0.0005
          and abs(ev0 + ev1) < 0.0005, "invalid EV or BR")
    pct = (br0 + br1) * 5000 / 2000
    check(0 <= pct and abs(pct - record["half_pct"]) < 1e-12, "half NashConv")
    return values + (pct,)


def timings(t, old, row, r, s, audit):
    g, calls, seconds = t["graph"], t["calls"], t["seconds"]
    entries = ("parallel", "gather") if old else ("showdown",)
    check(g["entries"] == row["entries"] == {k: [882, 889056] for k in entries}
          and g["nodes_per_round"] == row["kernels"] == (6111 if old else 5229)
          and g["graph_launches"] == calls["submit"] == 32, "training graph")
    frames, evaluations = t["frames"], t["evaluation"]
    count = 9256 if old else 7492
    check(len(frames) == calls["wait"] == 16 and calls["training"] == 2
          and calls["evaluation"] == 2 and calls["eval_launch"] == 2 * count
          and [(x[1], x[4]) for x in evaluations] == [(16, count), (32, count)],
          "graph replay or evaluation")
    previous = 0
    for part, point in enumerate(r["schedule"]["curve"]):
        for start, rounds, host, stream, launch, sync in frames[8*part:8*part+8]:
            check(rounds == 2 and start >= previous and host >= launch + sync > 0
                  and stream > 0 and min(launch, sync) >= 0, "training frame")
            previous = start + host
        start, _, host, stream, _ = evaluations[part]
        check(start >= previous and host >= point["eval_s"] > 0 and stream > 0
              and sum(f[2] for f in frames[:8*part+8]) <= point["train_s"]
              <= seconds["training"], "checkpoint timing")
        previous = start + host
    result = dict(train_s=r["gpu"]["train_s"], stream_s=sum(f[3] for f in frames),
                  evaluation_s=seconds["evaluation"], export_s=seconds["export"],
                  worker_s=s["worker_s"], audit_s=audit["audit_s"],
                  preflight_s=s["preflight_s"], e2e_s=s["end_to_end_s"])
    check(all(math.isfinite(v) and v > 0 for v in result.values())
          and all(result[k] == row[k] for k in ("train_s", "worker_s", "stream_s",
                                                 "audit_s", "e2e_s")), "timing totals")
    check(r["gpu"]["wall_s"] <= r["secondsThroughValidation"]
          <= r["totalSeconds"] <= s["worker_s"]
          and seconds["training"] + seconds["evaluation"] + seconds["export"]
          <= r["totalSeconds"]
          and s["preflight_s"] + s["worker_s"] + audit["audit_s"] <= s["end_to_end_s"],
          "wall clock order")
    return result


def run(folder, name, row, raw):
    old = name.startswith("A")
    backend = "tile" if old else "showdown"
    check(row == read(folder / "metrics.json") and row["name"] == name
          and row["backend"] == backend, "ABBA metrics")
    check((folder / "input.json").read_bytes() == raw, "wrong synthetic input")
    p, r, s, audit, banks, t = [
        read(folder / (file + ".json")) for file in
        ("preflight", "receipt", "status", "audit", "bank-digests", "timeline")
    ]
    check(all(x["inputSha256"] == sha256(raw).hexdigest() for x in (p, r, s, banks))
          and s["board"] == BOARD and s["ok"] and s["exploratory"] and not s["scan"]
          and p["admission"] == "estimated", "job identity")
    device = r["device"]["uuid"]
    for x in (p, r):
        check(x["ok"] and device and x["device"]["uuid"] == device
              and x["protocol"] == "riverline-cuda-worker/1"
              and x["publicNodes"] == s["nodes"] == row["nodes"] == NODES
              and x["handCounts"] == [671, 451] and x["fp32TableBytes"] == STATE
              and x["estimatedGpuBufferBytes"] == r["estimatedGpuBufferBytes"]
              and x["reserveBytes"] == 512 << 20 and x["runtimeMarginBytes"] == 384 << 20
              and x["limitBytes"] == 10 << 30, "device or layout")
    check(valid_hash(row["build"]) and row["build"] == r["buildSha256"]
          and r["algorithm"] == "alternating-dcfr-1.5-0-2-f32/1", "worker build")
    plan = r["schedule"]
    curve = plan["curve"]
    check(s["schedule"] == ["--dcfr", "--rounds", "32", "--checkpoints", "16"]
          and s["iterations"] == plan["limit"] == 32 and plan["delay"] == 0
          and plan["targetHalfPct"] is None
          and s["stop"] == r["stopReason"] == "iteration-limit"
          and [x["rounds"] for x in curve] == plan["checkpoints"] == [16, 32]
          and all(x["nodes"] == NODES and x["state_bytes"] == STATE for x in curve)
          and 0 < curve[0]["train_s"] < curve[1]["train_s"]
          and curve[-1] == r["gpu"], "DCFR checkpoints")
    values = [payoffs(x) for x in [*curve, audit]]
    zero = abs(audit["bb_ev"] + audit["sb_ev"])
    delta = max(abs(audit[k] - r["gpu"][k]) for k in FIELDS)
    check(zero == audit["zero_sum"] < 1e-7 and audit["threads"] == 4
          and delta == audit["gpu_max_delta"] == row["gpu_max_delta"] < 2e-4
          and audit["half_pct"] == row["half_pct"] == s["sameTreeHalfPct"], "FP64 audit")
    confirm(r, folder / "residency.csv.gz")
    check(r["memory"]["peak_temp"] == row["peak_C"]
          and r["memory"]["local_peak"] == s["localPeak"] == row["peak_MiB"] * 2**20,
          "peak measurements")
    strategy = policy(raw, banks, r, s, audit, row)
    elapsed = timings(t, old, row, r, s, audit)
    return (device, strategy, values, s["sources"]), elapsed


def verify(root):
    plan = read(root / "plan.json")
    check(plan.get("board") == BOARD, "expected second board Qs9s4h")
    check(plan["wide"] is True and plan["profile"] == G and plan["rounds"] == 32
          and plan["order"] == "ABBA" and all(plan[k] == v for k, v in PINS.items())
          and plan["harness"]["worker.py"] == WORKER
          and plan["harness"]["compare.py"] == COMPARE, "V01 plan")
    rows = read(root / "summary.json")
    check(tuple(x["name"] for x in rows) == NAMES, "ABBA order")
    a, b, c, d = (x["build"] for x in rows)
    check(a == d != b == c, "backend builds")
    raw = expected_input()
    runs, signatures = {}, []
    for name, row in zip(NAMES, rows, strict=True):
        signature, runs[name] = run(root / name, name, row, raw)
        signatures.append(signature)
        check(signature == signatures[0], "different device, strategy, EV/BR or sources")
    return dict(
        verified=True, board=BOARD, widths=[671, 451], rounds=32,
        input_sha256=sha256(raw).hexdigest(), strategy=signatures[0][1],
        audit_half_pct=signatures[0][2][-1][-1], runs=runs,
        paired={k: paired([runs[n][k] for n in NAMES]) for k in runs["A1"]},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.batch), allow_nan=False, indent=2))
    except Exception as exc:
        # Never echo untrusted values, paths, identifiers or raw receipts.
        print("Invalid V01 batch:", type(exc).__name__, file=sys.stderr)
        sys.exit(1)
