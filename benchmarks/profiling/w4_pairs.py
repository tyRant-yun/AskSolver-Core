"""Offline paired review of the W4 public time-to-solution experiment."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from math import fsum
from pathlib import Path
import random
import struct
import sys

from verify_tts import (
    ACTIONS, Game, InvalidEvidence, PROTOCOL, check, compatible, number, quality, schedule,
    timeline, timing,
)
from verify_wide import NODES, STATE, confirm, expected_input, payoffs, read, valid_hash
from game import DECK, FORMAT, MAGIC, Tree

BOARDS = ("Qs9s4h", "8h7d2c")
LABELS = ("A1", "B1", "B2", "A2")
POINTS = [64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416,
          448, 464, 480, 496, 512, 544, 576, 640, 704, 768]
TARGET = 0.1
W2 = "22e254b6b6ec01c920cec8ea11876a50f3e0c987a7f72aa857d7fa33f008a3a9"
RECORDS = ("tts.json", "status.json", "receipt.json", "audit.json", "input.json",
           "root.json", "timeline.json", "policy.rlp", "residency.csv.gz")


def spec(board):
    data = json.loads(expected_input())
    data["board"] = [board[i:i+2] for i in range(0, 6, 2)]
    cards = [c for c in DECK if c not in data["board"]]
    hands = [a + b for a, b in combinations(cards, 2)]
    random.Random(93).shuffle(hands)
    data["ranges"] = [dict.fromkeys(hands[:671], 1.0), dict.fromkeys(hands[-451:], 1.0)]
    return data


def first_hit(curve, stop):
    check(curve and [p["rounds"] for p in curve] == POINTS[:len(curve)], "checkpoint prefix")
    hits = []
    for point in curve:
        pct = payoffs(point)[-1]
        check((pct <= TARGET) == (point["half_pct"] <= TARGET), "threshold rounding")
        if pct <= TARGET:
            hits.append(point["rounds"])
    last = curve[-1]["rounds"]
    if hits:
        check(hits == [last] and stop == "gpu-checkpoint-target", "first hit")
        return last
    check(last == POINTS[-1] and stop == "iteration-limit", "iteration limit")
    return None


def query_archive(path, raw, r, status, audit, root, game, tts):
    # Read the committed manifest and root vectors. The archived root query
    # already ran the reader's all-bank checks, so avoid a second 2 GiB scan.
    anchor = r["manifestSha256"]
    check(root["ok"] is True and root["protocol"] == PROTOCOL
          and root["manifestSha256"] == anchor == status["manifestSha256"], "query identity")
    with path.open("rb") as fp:
        size = fp.seek(0, 2)
        check(size >= 48 and size == status["archiveBytes"] == audit["archive_bytes"],
              "archive bytes")
        fp.seek(-48, 2)
        digest, length, magic = struct.unpack("<32sQ8s", fp.read(48))
        check(magic == MAGIC and 0 < length <= 2**22 and size - 48 - length == STATE // 2,
              "commit footer")
        fp.seek(-48 - length, 2)
        blob = fp.read(length)
        check(sha256(blob).digest() == digest and digest.hex() == anchor, "archive digest")
        manifest = json.loads(blob)
        check(manifest["input"].encode() == raw and manifest["format"] == FORMAT
              and manifest["outcome"] == "complete"
              and manifest["summary"] == {k: v for k, v in r.items()
                  if k not in ("ok", "protocol", "manifestSha256", "totalSeconds")},
              "manifest binding")
        banks = manifest["banks"]
        check(len(banks) == 50 and all(map(valid_hash, banks)), "strategy banks")
        check(sha256(bytes.fromhex("".join(banks))).hexdigest() == tts["strategy"],
              "strategy signature")
        width = game.widths[0]
        offset = Tree(game).trunk[0].offset
        data = []
        for index in range(len(ACTIONS)):
            fp.seek(4 * (offset + width * index))
            data.append(struct.unpack("<100f", fp.read(400)))
    page = root["page"]
    check(page["path"] == [] and page["board"] == game.spec["board"]
          and page["kind"] == "decision" and page["actor"] == 0 and page["counts"] == game.widths
          and page["absoluteReach"] == 1 and page["actions"] == ACTIONS
          and len(page["rows"]) == 100, "root page")
    masses = compatible(*game.masks, game.weights[1])
    for index, (row, weights) in enumerate(zip(page["rows"], zip(*data), strict=True)):
        check(all(number(v) and v >= 0 for v in weights), "root weights")
        total = fsum(weights)
        expected = [v / total if total else 1 / len(ACTIONS) for v in weights]
        check(row["index"] == index and row["combo"] == game.hands[0][index]
              and row["reach"] == 1 and row["compatibleMass"] == masses[index]
              and len(row["strategy"]) == len(expected)
              and all(number(x) and abs(x-y) <= 1e-12
                      for x, y in zip(row["strategy"], expected, strict=True)), "root strategy")


def inspect(folder, board, label):
    if not folder.is_dir():
        raise FileNotFoundError
    present = [name for name in RECORDS if (folder / name).is_file()]
    status_path = folder / "status.json"
    if status_path.is_file() and read(status_path).get("ok") is False:
        return None, dict(status="failed", passed=False, evidence=present)
    if len(present) != len(RECORDS):
        return None, dict(status="incomplete", passed=False, evidence=present)

    tts, s, r, audit, root, events = [
        read(folder / (k + ".json"))
        for k in ("tts", "status", "receipt", "audit", "root", "timeline")
    ]
    raw = (folder / "input.json").read_bytes()
    data = json.loads(raw)
    check(data == spec(board), "frozen public input")
    game = Game(data)
    input_hash = sha256(raw).hexdigest()
    gamma = 2 if label[0] == "A" else 3
    algorithm = f"alternating-dcfr-1.5-0-{gamma}-f32/1"
    check(r["inputSha256"] == s["inputSha256"] == tts["input_sha256"] == input_hash
          and r["protocol"] == PROTOCOL and r["ok"] is s["ok"] is True
          and s["board"] == data["board"] and s["scan"] is False
          and r["publicNodes"] == s["nodes"] == NODES
          and r["handCounts"] == [671, 451] and r["fp32TableBytes"] == STATE
          and r["algorithm"] == tts["algorithm"] == algorithm
          and valid_hash(r["buildSha256"]) and tts["kernel"] == W2, "run identity")
    device = tuple(r["device"][k] for k in ("uuid", "name", "driverApi"))
    check(all(device), "device identity")
    preflight = folder / "preflight.json"
    if preflight.is_file():
        pre = read(preflight)
        check(pre["ok"] is True and pre["inputSha256"] == input_hash
              and tuple(pre["device"][k] for k in ("uuid", "name", "driverApi")) == device
              and pre["estimatedGpuBufferBytes"] == r["estimatedGpuBufferBytes"],
              "preflight identity")
    plan, gpu = r["schedule"], r["gpu"]
    curve = plan["curve"]
    check(plan["limit"] == POINTS[-1] and plan["checkpoints"] == POINTS
          and tts["target_pct"] == plan["targetHalfPct"] == TARGET and plan["delay"] == 0
          and s["schedule"] == schedule(POINTS[-1], POINTS[:-1], TARGET)
          and r["stopReason"] == s["stop"] == tts["stop"]
          and gpu == curve[-1] and gpu["rounds"] == s["iterations"] == tts["rounds"]
          and all(p["nodes"] == NODES and p["state_bytes"] == STATE for p in curve),
          "solve schedule")
    hit = first_hit(curve, r["stopReason"])
    pct = quality(audit, gpu)
    passed = hit is not None and pct <= TARGET
    check(s["sameTreeHalfPct"] == audit["half_pct"] == tts["half_pct"]
          and tts["passed"] is passed, "result status")
    confirm(r, folder / "residency.csv.gz")
    check(r["memory"]["local_peak"] == s["localPeak"]
          and gpu["wall_s"] <= r["totalSeconds"] <= s["worker_s"]
          and gpu["train_s"] == tts["train_s"]
          and events["graph"]["entries"] == {"new": [882, 889056]}, "W2 execution")
    timeline(events, [p["rounds"] for p in curve], r)
    query_archive(folder / "policy.rlp", raw, r, s, audit, root, game, tts)
    seconds = timing(tts, s, audit)
    rounds = gpu["rounds"]
    return (device, input_hash, W2), dict(
        status="passed" if passed else "quality_miss", passed=passed, gamma=gamma,
        rounds=rounds, stop=r["stopReason"], first_hit=hit, fp64_half_pct=pct,
        train_s=gpu["train_s"], solve_s=tts["solve_s"], query_s=tts["query_s"],
        tts_s=seconds, within_90s=passed and seconds <= 90,
        within_384_rounds=passed and rounds <= 384,
        meets_goal=passed and seconds <= 90 and rounds <= 384,
    )


def compare(runs):
    pairs = []
    for old_label, new_label in (("A1", "B1"), ("A2", "B2")):
        old, new = runs[old_label], runs[new_label]
        pair = dict(a=old_label, b=new_label, comparable=old["passed"] and new["passed"],
                    b_meets_goal=new.get("meets_goal", False))
        if pair["comparable"]:
            pair.update(old_s=old["tts_s"], new_s=new["tts_s"],
                        saved_s=old["tts_s"] - new["tts_s"],
                        reduction_pct=100 * (1 - new["tts_s"] / old["tts_s"]),
                        rounds_saved=old["rounds"] - new["rounds"])
        pairs.append(pair)
    aggregate = None
    if all(p["comparable"] for p in pairs):
        old, new = (fsum(p[k] for p in pairs) / 2 for k in ("old_s", "new_s"))
        aggregate = dict(old_s=old, new_s=new, saved_s=old-new,
                         reduction_pct=100*(1-new/old),
                         rounds_saved=fsum(p["rounds_saved"] for p in pairs) / 2)
    return dict(pairs=pairs, mean=aggregate)


def report(root: Path):
    boards = {}
    plan_path = root / "plan.json"
    plan_valid = None
    if plan_path.is_file():
        try:
            plan = read(plan_path)
            plan_valid = (
                plan["boards"] == {b: spec(b)["board"] for b in BOARDS}
                and plan["order"] == [["A1", 2], ["B1", 3], ["B2", 3], ["A2", 2]]
                and plan["points"] == POINTS and plan["backend"] == "W2"
                and plan["target_pct"] == TARGET and plan["budget_s"] == 90
                and plan["budget_rounds"] == 384
            )
        except (ValueError, OSError, KeyError, TypeError):
            plan_valid = False
    hardware = None
    for board in BOARDS:
        runs = {}
        input_key = None
        for label in LABELS:
            try:
                key, run = inspect(root / f"{board}-{label}", board, label)
                if key is not None:
                    device, game, kernel = key
                    check(hardware in (None, device) and input_key in (None, (game, kernel)),
                          "paired hardware or input")
                    hardware, input_key = device, (game, kernel)
            except FileNotFoundError:
                run = dict(status="missing", passed=False)
            except (ValueError, OSError, EOFError, KeyError, TypeError, IndexError,
                    ArithmeticError, struct.error) as exc:
                reason = str(exc) if isinstance(exc, InvalidEvidence) else type(exc).__name__
                run = dict(status="invalid", passed=False, reason=reason)
            runs[label] = run
        comparisons = compare(runs)
        if plan_valid is False:
            for pair in comparisons["pairs"]:
                for key in ("old_s", "new_s", "reduction_pct", "rounds_saved", "saved_s"):
                    pair.pop(key, None)
                pair.update(comparable=False, reason="batch plan")
            comparisons["mean"] = None
        boards[board] = dict(runs=runs, **comparisons)
    return dict(target_pct=TARGET, goals=dict(tts_s=90, rounds=384),
                plan_valid=plan_valid, boards=boards)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    result = report(parser.parse_args().root)
    print(json.dumps(result, allow_nan=False, indent=2))
    complete = all(run["status"] in ("passed", "quality_miss")
                   for b in result["boards"].values() for run in b["runs"].values())
    return 0 if complete and result["plan_valid"] is not False else 2


if __name__ == "__main__":
    sys.exit(main())
