"""Offline verification from the exported pack. No hidden ranges, CUDA or saved policies."""

import argparse
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from menus import (
    DEV,
    HERE,
    HOLDOUT,
    SEATS,
    W,
    check,
    digest,
    key,
    parse_board,
    profile,
    read,
)
from cases import FIXED, G, challenge, edits, unpack
from protocol import DEEP, REFERENCE, SCOUT, SOLVE, TRANSFER
from evaluate import resident
from game import DCFR, DECK, VERSION, Game, Tree
from selection import choose, from_file
from telemetry import confirm
from values import total_loss, value


def close(a, b, tol=1e-9):
    check(abs(a - b) <= tol, (a, b))


def shape(data, counts, config):
    # Live pitches change by runout. The exact total depends only on positive widths.
    cards = (x for x in DECK if x not in data["board"])
    hands = ["".join(x) for x in combinations(cards, 2)]
    ranges = [dict.fromkeys(hands[:n], 1.0) for n in counts]
    game = Game(
        dict(format=VERSION, **data, ranges=ranges, streetMenus=config["streetMenus"])
    )
    t = Tree(game)
    return t.nodes, t.state, t.estimate


def check_job(folder, info, job):
    p, r, a, status = (job[k] for k in ("preflight", "receipt", "audit", "status"))
    g = r["gpu"]
    resident(r)
    for row in (p, r):
        free = min(row["device"][k] for k in ("cudaFreeBytes", "nvmlFreeBytes"))
        available = min(row["limitBytes"], free - row["reserveBytes"])
        check(
            row["reserveBytes"] == 512 << 20
            and row["runtimeMarginBytes"] == 384 << 20
            and row["limitBytes"] <= 10 << 30
            and row["estimatedGpuBufferBytes"] + row["runtimeMarginBytes"] <= available
            and row.get("availableBytes", available) == available,
            "admission budget",
        )
    check(
        r["ok"]
        and p["ok"]
        and status["ok"]
        and p["inputSha256"] == r["inputSha256"] == status["inputSha256"]
        and status["manifestSha256"] == r["manifestSha256"]
        and p["admission"] == "estimated"
        and p["device"]["name"] == r["device"]["name"]
        and p["device"]["driverApi"] == r["device"]["driverApi"]
        and status["localPeak"] == r["memory"]["local_peak"]
        and status["board"] == info["spot"]["board"]
        and status["scan"] == ("sweep" in job)
        and r["algorithm"] == DCFR
        and "ranges" not in job["profile"],
        "receipt identity",
    )
    check(
        p["handCounts"] == r["handCounts"]
        and g["nodes"] == status["nodes"] == p["publicNodes"] == r["publicNodes"]
        and r["fp32TableBytes"] == p["fp32TableBytes"] == g["state_bytes"]
        and p["estimatedGpuBufferBytes"] == r["estimatedGpuBufferBytes"],
        "layout receipt",
    )
    check(
        shape(info["spot"], p["handCounts"], job["profile"])
        == (g["nodes"], g["state_bytes"], p["estimatedGpuBufferBytes"]),
        "plan re-expansion",
    )
    check(
        a["archive_bytes"] == status["archiveBytes"] > g["state_bytes"] // 2
        and r["readbackBytes"] == g["state_bytes"] // 2 + g["d2h"]
        and 0
        < g["train_s"]
        <= r["totalSeconds"]
        <= status["worker_s"]
        <= status["end_to_end_s"],
        "timing or traffic",
    )
    check(
        g["rounds"] == status["iterations"] and r["stopReason"] == status["stop"],
        "stopping identity",
    )
    plan = r["schedule"]
    trace = plan["curve"]
    check(
        [x["rounds"] for x in trace] == plan["checkpoints"][: len(trace)]
        and g == trace[-1],
        "missing checkpoint",
    )
    target = plan["targetHalfPct"]
    hit = [x for x in trace if target is not None and 0 <= x["half_pct"] <= target]
    check(
        (hit == [g] and r["stopReason"] == "gpu-checkpoint-target")
        if hit
        else (g["rounds"] == plan["limit"] and r["stopReason"] == "iteration-limit"),
        "stop not at first valid checkpoint",
    )
    check(
        a["zero_sum"] < 1e-7
        and a["gpu_max_delta"] < 0.0002
        and -1e-8 <= a["half_pct"] <= 0.5,
        "audit line",
    )
    close(a["zero_sum"], abs(a["bb_ev"] + a["sb_ev"]))
    close(a["half_pct"], status["sameTreeHalfPct"])
    close(a["half_pct"], (a["bb_br"] + a["sb_br"]) * 5000 / info["spot"]["pot"])
    close(
        a["gpu_max_delta"],
        max(abs(a[k] - g[k]) for k in ("bb_br", "sb_br", "bb_ev", "sb_ev")),
    )
    for i in range(2):
        value(a, i)
    if "flopPolicy" in job:
        from adaptation import verify_opening

        verify_opening(job, info["spot"])
    if "policyDigests" in job:
        from seal import verify as verify_banks

        verify_banks(job["policyDigests"], status)
    if "trace" in job:
        check(
            confirm(r, folder / job["trace"]) == job["coverage"],
            "telemetry disagreement",
        )
    else:
        check(
            info["board"] == DEV
            and job["job"] in ("ref", "scout", "pilot")
            and "traceSha256" not in r,
            "missing raw trace",
        )


def check_plan(job, pair, schedule):
    p = job["receipt"]["schedule"]
    from protocol import schedule as build

    check(
        job["profile"] == profile(*pair)
        and job["status"]["schedule"]
        == schedule
        == build(p["limit"], p["checkpoints"][:-1], p["targetHalfPct"]),
        ("menu or schedule", job["job"]),
    )


def load_board(root, board, verify=True):
    folder = root / board
    info = read(folder / "board.json")
    raw = [
        json.loads(line) for line in (folder / "jobs.jsonl").read_text().splitlines()
    ]
    jobs = {j["job"]: j for j in raw}
    check(
        info["board"] == board
        and info["spot"]["board"] == parse_board(board)
        and len(raw) == len(jobs),
        "board identity",
    )
    regs = info["registries"]
    idx = regs["index"]
    check({k for d in regs.values() for k in d.values()} == set(jobs), "missing job")
    if not verify:
        return info, jobs
    for job in jobs.values():
        check_job(folder, info, job)
        if "sweep" in job:
            rows = from_file(folder / job["sweep"])
            pair, detail, _ = choose(rows, info["spot"]["pot"])
            for s, seat in enumerate(SEATS):
                wide = next(
                    x for x in rows if x["seat"] == seat and x["menu"] == key(W)
                )
                close(wide["br_bb"], job["audit"][("bb_br", "sb_br")[s]])
            if idx["scout"] == job["job"]:
                pick = info["selection"]
                check(
                    all(v == pick[k] for k, v in detail.items())
                    and sha256(
                        gzip.decompress((folder / job["sweep"]).read_bytes())
                    ).hexdigest()
                    == pick["screenSha256"]
                    and pick["scoutManifest"] == job["receipt"]["manifestSha256"]
                    and profile(*pair) == info["online"]["profile"],
                    "selection mismatch",
                )
            if idx.get("pilot") == job["job"]:
                check(pair == G, "frozen profile mismatch")
    check_plan(jobs[idx["ref"]], (W, W), REFERENCE)
    ref = jobs[idx["ref"]]
    if "diagnostic" in ref:
        d = ref["diagnostic"]
        path = folder / ref["sweep" if board == DEV else "replication"]
        rows = from_file(path)
        pair, info_ref, _ = choose(rows, info["spot"]["pot"])
        for seat, code in zip(SEATS, ("bb_br", "sb_br")):
            wide = next(x for x in rows if x["seat"] == seat and x["menu"] == key(W))
            close(wide["br_bb"], ref["audit"][code])
        check(
            sha256(gzip.decompress(path.read_bytes())).hexdigest() == d["sha256"]
            and d["board"] == board
            and d["manifest"] == ref["status"]["manifestSha256"]
            and d["primary"] == info["online"]["profile"]
            and d["diagnostic"] == profile(*pair)
            and d["selected"] == [x["selected"] for x in info_ref["seats"]],
            "stability diagnostic",
        )
    check_plan(jobs[idx["scout"]], (W, W), SCOUT)
    if "pilot" in idx:
        check_plan(jobs[idx["pilot"]], (W, W), SCOUT)
    check(
        set(j["job"] for j in jobs.values() if "sweep" in j)
        == {idx[t] for t in ("scout", "pilot", "ref") if t == "scout" or board == DEV},
        "missing search data",
    )
    route = info["online"]
    scout, final = [jobs[idx[t]]["status"] for t in ("scout", "A")]
    check(
        route["ok"]
        and route["command"] == "run"
        and route["board"] == info["spot"]["board"]
        and route["recommendSeconds"] >= scout["end_to_end_s"]
        and route["solveSeconds"] == final["end_to_end_s"]
        and route["endToEndSeconds"]
        >= route["recommendSeconds"] + route["solveSeconds"]
        and route["peakLocalBytes"] == max(scout["localPeak"], final["localPeak"])
        and route["scoutIterations"] == scout["iterations"]
        and all(
            route[k] == final[k]
            for k in (
                "iterations",
                "nodes",
                "stop",
                "sameTreeHalfPct",
                "manifestSha256",
            )
        )
        and route["evOopBB"] == jobs[idx["A"]]["audit"]["bb_ev"]
        and route["gpuTargetMet"] == (final["sameTreeHalfPct"] <= 0.035),
        "online receipt",
    )
    if board != DEV:
        order = [x["event"] for x in info["events"]]
        check(
            order.index("fixed-complete") < order.index("online-start"), "holdout order"
        )
    if info.get("usage"):
        from usage import verify_usage

        cards = [x for x in DECK if x not in info["spot"]["board"]]
        hands = [{"".join(cards[:2]): 1.0}, {"".join(cards[2:4]): 1.0}]
        for name, source in info["usage"].items():
            check(name in {"direct", "paired", "reference"}, "unexpected usage role")
            tags = (
                ("ref",)
                if name == "reference"
                else ("A",)
                if name == "direct"
                else ("A0", "A1")
            )
            anchors = [jobs[idx[x]]["status"]["manifestSha256"] for x in tags]
            cfg = jobs[idx["ref" if name == "reference" else "A"]]["profile"]
            game = Game(
                dict(
                    format=VERSION,
                    **info["spot"],
                    ranges=hands,
                    streetMenus=cfg["streetMenus"],
                )
            )
            with gzip.open(folder / source, "rt", encoding="utf-8") as fp:
                verify_usage(game, json.load(fp), anchors)
    adaptive = unpack(info["online"]["profile"])
    for tag, m in {**FIXED, "A": adaptive}.items():
        seq = [idx[tag + x] for x in ("", "0", "1")]
        direct, oop, ip = (jobs[x] for x in seq)
        check_plan(direct, m, SOLVE)
        check_plan(oop, (m[0], W), DEEP if board == DEV else TRANSFER)
        check_plan(ip, (W, m[1]), DEEP if board == DEV else TRANSFER)
        overlay = info["panels"][tag]
        check(
            overlay["jobs"] == seq
            and overlay["manifests"]
            == [jobs[k]["receipt"]["manifestSha256"] for k in seq],
            "stitch anchors",
        )
        close(
            overlay["robustHalfBB"], (oop["audit"]["sb_br"] + ip["audit"]["bb_br"]) / 2
        )
        close(
            overlay["robustHalfBB"],
            total_loss((oop["audit"], ip["audit"])).high / 2 - 1e-7,
        )
        close(
            overlay["stitchedHalfBB"],
            (overlay["sharedOOP"]["sb_br"] + overlay["sharedIP"]["bb_br"]) / 2,
        )
        for s, side in enumerate(("sharedOOP", "sharedIP")):
            br = ("sb_br", "bb_br")[s]
            check(
                overlay[side][br] + 1e-7 >= direct["audit"][br]
                and (oop, ip)[s]["audit"][br] + 1e-7 >= overlay["robustCompact"][br],
                "opponent lost options",
            )
    for name, s, m, w in [*edits(), *challenge()]:
        section = (
            "challenge"
            if name.startswith("X")
            else "flop"
            if name in ("plus50", "plus150", "no33", "no75")
            else "later"
        )
        if (
            section == "flop"
            and section not in regs
            and name + str(s) in regs.get("controls", {})
        ):
            section = "controls"
        if section in regs:
            check_plan(
                jobs[regs[section][name + str(s)]],
                (m, w) if not s else (w, m),
                DEEP if section in ("flop", "controls") else TRANSFER,
            )
    if "controls" in regs:
        check(
            set(regs["controls"]) == {"no330", "no750"} and board == DEV,
            "unexpected archived control",
        )
    from adaptation import verify_effects

    verify_effects(info, jobs)
    return info, jobs


def verify_pack(root):
    manifest = read(root / "manifest.json")
    check(manifest["format"] == "riverline-size-evidence/1", "unsupported pack")
    boards = manifest["boards"]
    check(
        0 < len(boards) == len(set(boards)) and set(boards) <= {DEV, *HOLDOUT},
        "board registry",
    )
    actual = {
        p.relative_to(root).as_posix(): digest(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p != root / "manifest.json"
    }
    check(actual == manifest["sha256"], "pack checksum")
    return {b: load_board(root, b) for b in manifest["boards"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=HERE / "results/evidence")
    args = parser.parse_args()
    data = verify_pack(args.root)
    print(
        "Verified",
        len(data),
        "boards,",
        sum(len(j) for i, j in data.values()),
        "distinct solves",
    )
