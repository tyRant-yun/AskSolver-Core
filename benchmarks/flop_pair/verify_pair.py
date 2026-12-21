"""Offline P1 replay from fingerprints, checkpoint values and residency samples.

Replays decisions, tree counts, BR arithmetic and timing. Recomputing a policy
best response itself requires the original private RLP and the FP64 judge.
"""

import argparse
from hashlib import sha256
from functools import lru_cache
import json
from math import isclose
from pathlib import Path

from measure import ARMS, DEV, HOLDOUT, PIN, SCRIPTS, TRIALS, settings
from search import choose, design, propose, score
from spot import (
    BASE,
    BEHIND,
    CAP,
    FIXED,
    HERE,
    POT,
    REFERENCE,
    check,
    digest,
    pct,
    profile,
    read,
)
from game import DCFR, RUNTIME, Game, Tree
from menus import build_input, parse_board
from telemetry import confirm
from evaluate import resident
from seal import verify as verify_seal
from evidence import safe_json, source_manifest
from runner import fingerprint


@lru_cache(1)
def sizing_sources():
    return fingerprint()


def original_digest(d):
    text = json.dumps(d, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    return sha256(text.encode("utf-8")).hexdigest()


def close(x, y, eps=1e-9):
    check(isclose(x, y, abs_tol=eps, rel_tol=1e-12), f"expected {x} ~= {y}")


def check_receipt(root, item):
    pre, r = item["preflight"], item["receipt"]
    a, s = item["audit"], item["status"]
    resident(r)
    check(item["coverage"] == confirm(r, root / item["trace"]), "coverage mismatch")
    check(
        pre["ok"]
        and r["ok"]
        and pre["admission"] == "estimated"
        and r["inputSha256"] == pre["inputSha256"] == s["inputSha256"]
        and r["limitBytes"] == pre["limitBytes"] == CAP
        and r["estimatedGpuBufferBytes"] == pre["estimatedGpuBufferBytes"]
        and r["estimatedGpuBufferBytes"] + RUNTIME <= pre["availableBytes"]
        and r["manifestSha256"] == s["manifestSha256"]
        and r["publicNodes"] == s["nodes"] == pre["publicNodes"]
        and r["stopReason"] == s["stop"] == "iteration-limit"
        and r["gpu"] == r["schedule"]["curve"][-1]
        and r["contextVerified"]
        and r["gpu"]["rounds"] == s["iterations"],
        "launch identity",
    )
    delta = max(abs(r["gpu"][k] - a[k]) for k in ("sb_ev", "bb_ev", "bb_br", "sb_br"))
    close(delta, a["gpu_max_delta"])
    check(
        delta < 0.0002
        and abs(a["sb_ev"] + a["bb_ev"]) < 1e-7
        and -a["bb_br"] <= a["sb_ev"] + 1e-8 <= a["sb_br"] + 2e-8,
        "FP64 audit",
    )
    close(a["half_pct"], (a["bb_br"] + a["sb_br"]) * 5000 / POT)
    close(a["half_pct"], s["sameTreeHalfPct"])


@lru_cache(96)
def census(prices, widths):
    # Tree and packed cell counts depend on physical widths, not hand weights.
    # Do not solve this shape-only descriptor or infer hidden input ranges.
    stub = dict(
        board=parse_board(DEV),
        pot=POT,
        stack=BEHIND,
        minBet=100,
        ranges=[{"KdAc": 1}, {"AhJs": 1}],
    )
    g = Game(build_input(stub, profile(prices)))
    g.widths = list(widths)
    t = Tree(g)
    ip = t.trunk[dict(t.trunk[0].edges)[0]]
    actual = [a for a, _ in ip.edges if a]
    check(actual == list(prices), "amount drift")
    replies = {str(a): list(dict(t.trunk[j].edges)) for a, j in ip.edges if a}
    return dict(
        prices=list(prices),
        pct=list(map(pct, prices)),
        replies=replies,
        nodes=t.nodes,
        cells=t.state // 8,
        turnCells=t.turn_cells,
        riverCells=t.river_cells,
        estimated=t.estimate,
        admissionBytes=t.estimate + RUNTIME,
    )


def shape(r, desc):
    expected = census(tuple(desc["prices"]), tuple(r["handCounts"]))
    check(
        all(desc[k] == v for k, v in expected.items())
        and r["publicNodes"] == desc["nodes"]
        and r["handCounts"] == desc["hands"]
        and r["fp32TableBytes"] == 8 * desc["cells"]
        and r["estimatedGpuBufferBytes"] == desc["estimated"],
        "shape census",
    )


def job(root, j, cfg, board):
    safe_json(j)
    check_receipt(root, j)
    f, v, s, a, r = j["flow"], j["result"], j["status"], j["audit"], j["receipt"]
    phase = (
        "screen"
        if "/probe-" in j["label"]
        else "holdback"
        if j["label"].startswith("audit/")
        else "validation"
    )
    trial = phase == "screen"
    ticks = cfg["screen"] if trial else cfg["validation"]
    shape(r, v["shape"])
    verify_seal(j["banks"], s)
    check(
        s["ok"]
        and s["sources"] == sizing_sources()
        and s["exploratory"] == trial
        and s["board"] == parse_board(board)
        and not s["scan"]
        and r["algorithm"] == DCFR
        and [x["rounds"] for x in r["schedule"]["curve"]] == v["ticks"] == ticks
        and r["schedule"]["targetHalfPct"] is None
        and v["phase"] == phase
        and v["retained"] != trial
        and v["pair"] == v["shape"]["prices"]
        and v["manifest"] == r["manifestSha256"]
        and v["input"] == r["inputSha256"]
        and v["build"] == r["buildSha256"]
        and v["strategy"] == j["banks"]["strategySha256"]
        and v["coverage"] == j["coverage"]
        and all(v["ev"][k] == a[k] for k in v["ev"])
        and v["device_peak"] == r["memory"]["peak_used"]
        and v["local_peak"] == r["memory"]["local_peak"]
        and v["lower"] == -a["bb_br"]
        and v["upper"] == a["sb_br"]
        and (trial or a["half_pct"] <= cfg["maxAcceptableHalfPct"]),
        "job contract",
    )
    if phase == "holdback":
        check(
            j["done"]["sha"] == original_digest(v)
            and j["done"]["seconds"] >= v["wall_s"],
            "unsealed holdback",
        )
    close(v["score"], score(r["schedule"]["curve"]))
    check(
        f["passed"]
        and f["rounds"] == ticks[-1]
        and f["turn_banks"] == (1 if trial else 49)
        and min(f["hand_rows"]) > 0
        and f["max_relative"] == v["flow_error"] < 0.00003,
        "invalid reach check",
    )
    close(max(f["max_abs"]) / f["dcfr_weight"], f["max_relative"])
    for n in f["flop"]:
        close(sum(n["children"]), n["probability"])
        check(
            abs(n["mean_actual"] - n["mean_expected"]) <= max(f["max_abs"]) + 1e-8,
            "wrong raw realization",
        )
    for key, expected in (
        ("pre_s", s["preflight_s"]),
        ("train_s", r["gpu"]["train_s"]),
        ("subprocess_s", s["worker_s"]),
        ("fp64_s", a["audit_s"]),
        ("checkpoint_s", sum(x["eval_s"] for x in r["schedule"]["curve"])),
        ("validation_s", r["validationSeconds"]),
        ("seal_flow_s", f["seconds_with_rehash"]),
    ):
        close(v[key], expected)
    check(
        v["wall_s"]
        >= s["end_to_end_s"]
        >= v["pre_s"] + v["subprocess_s"] + v["fp64_s"] - 0.002
        and v["subprocess_s"] >= v["train_s"] + v["checkpoint_s"] + v["validation_s"],
        "overlapping timing buckets",
    )


def replay(board, path, cfg, partial=False):
    c = read(path / "control.json")
    safe_json(c)
    check(
        c["settings"] == PIN and c["board"] == board and c["same_device"],
        "configuration",
    )
    jobs = [
        json.loads(line)
        for line in (path / "jobs.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    labels = {j["label"]: j for j in jobs}
    check(len(labels) == len(jobs), "duplicate job")
    for j in jobs:
        job(path, j, cfg, board)
    check(
        len({j["result"]["build"] for j in jobs}) == 1
        and len({tuple(j["receipt"]["handCounts"]) for j in jobs}) == 1
        and len({j["result"]["shape"]["joint"] for j in jobs}) == 1,
        "different inputs",
    )
    expected = set()
    ctl = c["control"]
    selected = []
    seen = {}
    starters = ctl["fixed"]["launch"]
    check(
        [i["positiveBefore"] for i in starters["ranges"]] == [820, 1106]
        and [i["positiveAfter"] for i in starters["ranges"]]
        == jobs[0]["receipt"]["handCounts"],
        "SRP support",
    )
    for k in ARMS:
        launch = ctl[k]["launch"]
        check(
            launch["base"] == BASE
            and launch["settings"] == PIN
            and launch["reference"] == REFERENCE
            and launch["sources"] == {n: digest(HERE / n) for n in SCRIPTS}
            and launch["ranges"] == starters["ranges"]
            and launch["board"] == board
            and launch["design"]
            == (
                []
                if k == "fixed"
                else cfg["design"][: cfg["prefix"]]
                if k == "adaptive"
                else cfg["design"]
            ),
            "launch drift",
        )
        h = []
        proposals = ctl[k]["proposals"]
        check(len(proposals) == (0 if k == "fixed" else TRIALS), "probe count")
        for i, p in enumerate(proposals):
            key = f"{k}/probe-{i + 1:02}"
            v = labels[key]["result"]
            expected.add(key)
            pair, why = propose(k, h)
            check(
                p["pair"] == v["pair"] == list(pair)
                and why["rule"] == p["how"]["rule"]
                and p["previous"]
                == [dict(pair=x["pair"], score=x["score"]) for x in h],
                "feedback replay",
            )
            for field, value in why.items():
                if field != "rule":
                    close(value, p["how"][field])
            check(pair not in [tuple(a["pair"]) for a in h], "duplicate within arm")
            if pair in seen:
                old = seen[pair]
                check(
                    v["input"] == old["input"] and v["strategy"] == old["strategy"],
                    "shared prefix not deterministic",
                )
                close(v["score"], old["score"])
            seen[pair] = v
            h.append(v)
        pair = choose(h) if h else FIXED
        final = labels[k + "/final"]["result"]
        expected.add(k + "/final")
        selected.append(pair)
        record = ctl[k]["arm"]
        check(
            ctl[k]["selection"] == dict(pair=list(pair), scores=[v["score"] for v in h])
            and list(pair) == final["pair"] == record["selected"]
            and record["inputs"] == [v["input"] for v in h]
            and record["manifest"] == final["manifest"],
            "selection",
        )
        check(
            sum(x["wall_s"] for x in h) <= record["screen_s"] <= cfg["screenSeconds"]
            and final["wall_s"] <= record["validation_s"] <= cfg["validationSeconds"]
            and record["realized_s"] <= ctl[k]["clock"]["seconds"],
            "wall limit",
        )
        if k == "adaptive":
            check(
                set(h[cfg["prefix"]]["pair"]).isdisjoint(sum(design(), ())),
                "no actual new price",
            )
    finals = {p: labels[k + "/final"]["result"] for p, k in zip(selected, ARMS)}
    missed = []
    for pair, x in sorted(seen.items()):
        if pair in finals:
            y = finals[pair]
        else:
            key = f"audit/{pair[0]}-{pair[1]}"
            if key not in labels:
                missed.append(list(pair))
                continue
            expected.add(key)
            y = labels[key]["result"]
        check(y["input"] == x["input"], "different audit game")
        close(y["score"], x["score"], 1e-7)
    check(
        missed == c["missing"] and (partial or not missed) and expected == set(labels),
        "holdback coverage",
    )
    cmp = c["common"]
    done = c["completed"]
    shape(c["preflight"], cmp["shape"])
    admission = c["preflight"]
    check(
        sorted(set(sum(selected, ()))) == cmp["shape"]["prices"]
        and cmp["order"] == list(ARMS)
        and (admission["ok"] or admission["code"] == "gpu-out-of-memory")
        and admission["ok"]
        == (cmp["shape"]["admissionBytes"] <= admission["availableBytes"])
        and done["ok"]
        and done["comparison"] == original_digest(cmp)
        and done["settings"] == PIN
        and cmp["seconds"] <= done["common_s"] <= cfg["commonSeconds"]
        and cmp["manifests"]
        == done["manifests"]
        == [labels[k + "/final"]["result"]["manifest"] for k in ARMS],
        "joint identity",
    )
    close(done["physical_s"], sum(done["arms_s"].values()) + done["common_s"])
    for k, x in zip(ARMS, cmp["results"], strict=True):
        v = labels[k + "/final"]["result"]
        check(x["pair"] == v["pair"], "joint menu mismatch")
        close(x["lower"], v["lower"], 1e-8)
        close(x["lower"], -x["bb_br"])
        close(x["upper"], cmp["results"][0]["sb_br"])
        close(x["sb_br"], x["options"]["all_br"])
        close(x["options"]["pair_br"] + x["options"]["missing_bb"], x["upper"])
        close(x["sb_ev"] + x["bb_ev"], 0, 1e-7)
        close(x["half_pct"], (x["bb_br"] + x["sb_br"]) * 5000 / POT)
        close(sum(a["frequency_pct"] for a in x["options"]["actions"]), 100)
        close(done["charges_s"][k], ctl[k]["clock"]["seconds"] + done["common_s"])
        check(
            x["ip_gain"] >= -1e-8
            and x["bb_gain"] >= -1e-8
            and done["charges_s"][k] <= cfg["budgetSeconds"],
            "joint gap or deadline",
        )
        if k == "fixed":
            close(x["sb_ev"], v["ev"]["sb_ev"], 1e-8)
    return c, labels


def verify(root, boards=(DEV, HOLDOUT), partial=False):
    cfg = settings()
    check(list(map(list, design())) == cfg["design"], "offline design")
    index = read(root / "sha256.json")
    files = {
        p.relative_to(root).as_posix(): digest(p)
        for p in root.rglob("*")
        if p.is_file() and p != root / "sha256.json"
    }
    check(index == files, "public evidence checksum")
    if (root / "pilot").exists():
        note = read(root / "pilot" / "calibration.json")
        for j in note["jobs"].values():
            check_receipt(root / "pilot", j)
        b, a = [note["jobs"][k] for k in ("cal30", "fixed256")]
        check(
            not b["flow"]["passed"]
            and a["flow"]["passed"]
            and b["receipt"]["inputSha256"] == a["receipt"]["inputSha256"]
            and b["receipt"]["fp32TableBytes"] == a["receipt"]["fp32TableBytes"],
            "calibration",
        )
    snapshot = read(root / "runtime.json")
    program = snapshot["measured"]
    check(
        program == source_manifest(program["dll"])
        and snapshot["same_device"]
        and snapshot["response"] == digest(HERE.parent / "sizing" / "response.cpp"),
        "worker/FP64 source drift",
    )
    results = {}
    for b in boards:
        c, j = replay(b, root / b, cfg, partial)
        print(
            b,
            len(j),
            "fresh jobs,",
            sum(v["coverage"]["active"] for v in j.values()),
            "resident samples,",
            len(c["missing"]),
            "holdbacks pending",
        )
        results[b] = (c, j)
    check(
        {v["result"]["build"] for _, j in results.values() for v in j.values()}
        == {program["worker"]},
        "cross-board build",
    )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "evidence", type=Path, nargs="?", default=HERE / "results" / "evidence"
    )
    p.add_argument("--board", choices=[DEV, HOLDOUT])
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    verify(a.evidence, [a.board] if a.board else (DEV, HOLDOUT), a.partial)
