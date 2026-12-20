"""Verify a W3 fixed-input solve and its captured first root query offline."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

from verify_wide import (
    BOARD, FIELDS, NODES, STATE, confirm, expected_input, payoffs,
    policy, read, valid_hash,
)
from game import Game, compatible
from protocol import schedule

POINTS = [64, 96, 128, 160, 192, 224, 256, 288, 320, 384, 448, 512, 576, 640, 704, 768]
TARGETS = (0.5, 0.1, 0.03)
PROTOCOL = "riverline-cuda-worker/1"
ACTIONS = [
    dict(kind="check"),
    dict(kind="bet-to", toCbb=660, jam=False),
    dict(kind="bet-to", toCbb=1500, jam=False),
]


class InvalidEvidence(ValueError):
    """A failed check with a fixed, safe diagnostic."""


def check(condition, message):
    if not condition:
        raise InvalidEvidence(message)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def first_hit(curve, target, stop, points=POINTS):
    rounds = [point["rounds"] for point in curve]
    check(rounds and rounds == points[:len(rounds)], "checkpoint prefix")
    hit = None
    for point in curve:
        pct = payoffs(point)[-1]
        check((pct <= target) == (point["half_pct"] <= target), "checkpoint threshold")
        if hit is None and pct <= target:
            hit = point["rounds"]
    if hit is None:
        check(rounds[-1] == points[-1] and stop == "iteration-limit", "iteration limit")
    else:
        check(rounds[-1] == hit and stop == "gpu-checkpoint-target", "first hit")
    return hit


def quality(audit, gpu):
    pct = payoffs(audit)[-1]
    zero = abs(audit["bb_ev"] + audit["sb_ev"])
    delta = max(abs(audit[k] - gpu[k]) for k in FIELDS)
    check(zero == audit["zero_sum"] < 1e-7
          and delta == audit["gpu_max_delta"] < 2e-4 and audit["threads"] == 4,
          "FP64 audit")
    return pct


def query(root, manifest, raw, *, board=BOARD):
    check(root["ok"] is True and root["protocol"] == PROTOCOL
          and root["manifestSha256"] == manifest, "query receipt")
    page = root["page"]
    check(page["path"] == [] and page["board"] == board
          and page["counts"] == [671, 451] and page["absoluteReach"] == 1
          and page["kind"] == "decision" and page["actor"] == 0
          and page["actions"] == ACTIONS, "query root")
    game = Game(json.loads(raw))
    masses = compatible(*game.masks, game.weights[1])
    rows = page["rows"]
    check(len(rows) == 100, "root page size")
    for i, row in enumerate(rows):
        check(row["index"] == i and row["combo"] == game.hands[0][i]
              and row["reach"] == game.weights[0][i]
              and row["compatibleMass"] == masses[i], "root hand or reach")
        probs = row["strategy"]
        check(len(probs) == len(ACTIONS)
              and all(number(p) and 0 <= p <= 1 for p in probs)
              and abs(math.fsum(probs) - 1) <= 1e-12, "root strategy")
    return len(rows)


def timing(tts, status, audit):
    solve, query_s, total = (tts[k] for k in ("solve_s", "query_s", "tts_s"))
    parts = [status["preflight_s"], status["worker_s"], audit["audit_s"]]
    check(all(number(v) and v > 0 for v in [solve, query_s, total, *parts])
          and solve == status["end_to_end_s"]
          and math.fsum(parts) <= solve
          and solve + query_s <= total + 1e-6, "time to solution")
    return total


def timeline(times, rounds, receipt):
    graph, calls, seconds = (times[k] for k in ("graph", "calls", "seconds"))
    frames, evaluations = times["frames"], times["evaluation"]
    if "entries" in graph:
        entries = graph["entries"]
        names = set(entries)
        old = names == {"parallel", "gather"}
        check((old or names in ({"showdown"}, {"old"}, {"new"}))
              and all(v == [882, 889056] for v in entries.values())
              and graph["nodes_per_round"] == (6111 if old else 5229),
              "graph functions")
    check(graph["graph_launches"] == calls["submit"] == rounds[-1]
          and graph["nodes_per_round"] in (6111, 5229)
          and [e[1] for e in evaluations] == rounds
          and calls["evaluation"] == len(rounds)
          and calls["wait"] == len(frames)
          and all(f[1] == 2 and all(number(x) and x > 0 for x in f[2:4]) for f in frames)
          and sum(f[1] for f in frames) == rounds[-1], "timeline schedule")
    gpu = receipt["gpu"]
    check(math.fsum(f[2] for f in frames) <= gpu["train_s"] <= seconds["training"]
          and seconds["training"] <= receipt["totalSeconds"], "training timing")


def verify(folder, gamma=2, refined=False):
    points = sorted(POINTS+[464,480,496]) if refined else POINTS
    check(gamma in (2, 3), "unsupported gamma")
    raw = expected_input()
    check((folder / "input.json").read_bytes() == raw, "frozen Qs9s4h input")
    source_hash = sha256(raw).hexdigest()
    p, r, s, audit, banks, times, root, tts = [
        read(folder / (k + ".json"))
        for k in ("preflight", "receipt", "status", "audit", "bank-digests",
                  "timeline", "root", "tts")
    ]
    check(all(x["inputSha256"] == source_hash for x in (p, r, s, banks))
          and p["protocol"] == r["protocol"] == PROTOCOL
          and p["ok"] is r["ok"] is s["ok"] is True
          and s["board"] == BOARD and s["scan"] is False
          and p["admission"] == "estimated"
          and r["algorithm"] == f"alternating-dcfr-1.5-0-{gamma}-f32/1"
          and valid_hash(r["buildSha256"]), "job identity")
    check(p["device"]["uuid"] == r["device"]["uuid"]
          and p["publicNodes"] == r["publicNodes"] == s["nodes"] == NODES
          and p["fp32TableBytes"] == r["fp32TableBytes"] == STATE
          and p["handCounts"] == r["handCounts"] == [671, 451]
          and p["estimatedGpuBufferBytes"] == r["estimatedGpuBufferBytes"], "layout")
    target, plan = tts["target_pct"], r["schedule"]
    check(number(target) and target in TARGETS and plan["targetHalfPct"] == target
          and plan["delay"] == 0 and plan["limit"] == POINTS[-1]
          and plan["checkpoints"] == points and (not refined or target == 0.1)
          and s["schedule"] == schedule(points[-1], points[:-1], target),
          "target or schedule")
    curve = plan["curve"]
    hit = first_hit(curve, target, r["stopReason"], points)
    gpu = r["gpu"]
    check(gpu == curve[-1] and gpu["rounds"] == s["iterations"]
          and r["stopReason"] == s["stop"]
          and all(x["nodes"] == NODES and x["state_bytes"] == STATE for x in curve),
          "final checkpoint")
    fp64 = quality(audit, gpu)
    check(s["sameTreeHalfPct"] == audit["half_pct"], "audit binding")
    confirm(r, folder / "residency.csv.gz")
    check(r["memory"]["local_peak"] == s["localPeak"]
          and gpu["wall_s"] <= r["totalSeconds"] <= s["worker_s"], "receipt timing or peak")
    strategy = policy(raw, banks, r, s, audit, {"strategy": banks["strategySha256"]})
    rows = query(root, r["manifestSha256"], raw)
    timeline(times, [x["rounds"] for x in curve], r)
    if "kernel" in tts:
        check(tts["kernel"] == "22e254b6b6ec01c920cec8ea11876a50f3e0c987a7f72aa857d7fa33f008a3a9"
              and times["graph"]["entries"] == {"new": [882, 889056]}, "W2 identity")
    total = timing(tts, s, audit)
    expected_summary = dict(
        rounds=gpu["rounds"], train_s=gpu["train_s"], stop=r["stopReason"],
        half_pct=audit["half_pct"], algorithm=r["algorithm"], strategy=strategy,
        input_sha256=source_hash, peak_C=r["memory"]["peak_temp"],
        peak_MiB=r["memory"]["local_peak"] / 2**20,
    )
    check(all(tts.get(k, v) == v for k, v in expected_summary.items()), "TTS summary")
    passed = hit is not None and fp64 <= target
    check(tts["passed"] is passed, "reported acceptance")
    return dict(
        evidence_valid=True, passed=passed, board=BOARD, root_pot_cbb=2000,
        target_pct=target, gpu_half_pct=payoffs(gpu)[-1], fp64_half_pct=fp64,
        rounds=gpu["rounds"], first_hit=hit, stop=r["stopReason"],
        strategy_sha256=strategy, root_query_rows=rows,
        train_s=gpu["train_s"], solve_s=tts["solve_s"], query_s=tts["query_s"],
        tts_s=total, within_30s=passed and total <= 30,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--gamma", type=int, choices=[2, 3], default=2)
    parser.add_argument("--refined", action="store_true")
    args = parser.parse_args()
    try:
        result = verify(args.job, args.gamma, args.refined)
    except (ValueError, OSError, EOFError, KeyError, TypeError, IndexError, ArithmeticError) as exc:
        # Keep raw receipt fields and paths out of stdout and stderr.
        reason = str(exc) if isinstance(exc, InvalidEvidence) else type(exc).__name__
        print(json.dumps(dict(evidence_valid=False, reason=reason)), file=sys.stderr)
        return 2
    print(json.dumps(result, allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
