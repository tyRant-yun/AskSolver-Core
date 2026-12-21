"""Check a real short-horizon trajectory against its long-horizon control."""

import argparse
import json
from pathlib import Path

from fast import SHORT_PIN, THIRD, protocol, score_short, propose, choose, reference
from measure import CAP, TRIALS, safe_home
from evidence import collect, receipt, safe_json, seal
from menus import check, digest, read, write, table, build_input
from spot import profile, describe
from verify_pair import check_receipt, close, job, shape, verify_seal
from tables import prices, comparison
from game import MIB
from search import PREFIX


def export(home, transfer, source, target):
    target.mkdir(parents=True, exist_ok=False)
    control = read(home / "summary.json")
    spot, _ = reference(source, THIRD)
    pre = read(home / "preflight.json")
    path = home / "joint-input.json"
    check(
        read(path) == build_input(spot, profile(control["shape"]["prices"]))
        and digest(path) == pre["inputSha256"],
        "fast joint game",
    )
    ids = {
        pre["device"]["uuid"],
        read(transfer / THIRD / "preflight.json")["device"]["uuid"],
    }
    rows = []
    for i in range(1, TRIALS + 1):
        name = f"probe-{i:02}"
        d = home / name
        item = collect(d, target, name, ids)
        s = read(d / "scout.json")
        check(
            s["shape"] == describe(spot, s["pair"])
            and read(d / "input.json") == build_input(spot, profile(s["pair"])),
            "scout case",
        )
        item.update(scout=s, proposal=read(home / f"proposal-{i:02}.json"))
        rows.append(item)
    final = collect(home / "final", target, "short/final", ids)
    check(
        len(ids) == 1
        and read(home / "final/input.json")
        == build_input(spot, profile(final["result"]["pair"])),
        "wrong winner",
    )
    with (target / "jobs.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for v in [*rows, final]:
            f.write(safe_json(v) + "\n")
    data = dict(summary=control, preflight=receipt(pre), same_device=True)
    safe_json(data)
    write(target / "control.json", data)
    seal(target)


def duplicate_trial(current, prior):
    """Optional same-price replicate, already paid for. No scores feed back."""
    if not prior:
        return dict(repeat_of="", matched_banks="", gpu_max_delta="", fp64_max_delta="")
    a, b = current["result"], prior["result"]
    check(
        all(a[k] == b[k] for k in ("input", "build", "pair", "ticks", "shape"))
        and a["phase"] == b["phase"] == "validation",
        "different validation jobs",
    )
    metrics = ("sb_ev", "bb_ev", "sb_br", "bb_br")
    curves = (j["receipt"]["schedule"]["curve"] for j in (current, prior))
    old, new = (j["banks"]["banks"] for j in (prior, current))
    return dict(
        repeat_of=prior["label"],
        matched_banks=sum(x == y for x, y in zip(old, new, strict=True)),
        gpu_max_delta=max(
            abs(x[k] - y[k]) for x, y in zip(*curves, strict=True) for k in metrics
        ),
        fp64_max_delta=max(abs(a["ev"][k] - b["ev"][k]) for k in metrics),
    )


def verify(root, long_data):
    cfg, short = protocol()
    check(
        read(root / "sha256.json")
        == {
            p.relative_to(root).as_posix(): digest(p)
            for p in root.iterdir()
            if p.is_file() and p.name != "sha256.json"
        },
        "fast evidence changed",
    )
    data = read(root / "control.json")
    control = data["summary"]
    chosen = control["selection"]
    check(
        data["same_device"] and chosen["settings"] == SHORT_PIN, "unexpected experiment"
    )
    long = read(long_data / THIRD / "control.json")["run"]
    baseline = [
        json.loads(s)
        for s in (long_data / THIRD / "jobs.jsonl")
        .read_text(encoding="utf8")
        .splitlines()
    ]
    jobs = {v["label"]: v for v in baseline}
    raw = [
        json.loads(s)
        for s in (root / "jobs.jsonl").read_text(encoding="utf8").splitlines()
    ]
    history = []
    check(len(raw) == TRIALS + 1, "missing jobs")
    trace = []
    for i, item in enumerate(raw[:-1], 1):
        check_receipt(root, item)
        r = item["receipt"]
        v = item["scout"]
        shape(r, v["shape"])
        verify_seal(item["banks"], item["status"])
        check(
            item["flow"]["passed"]
            and item["status"]["exploratory"]
            and item["flow"]["rounds"] == 64
            and r["algorithm"] == cfg["algorithm"]
            and r["limitBytes"] == CAP
            and item["label"] == f"probe-{i:02}"
            and v["input"] == r["inputSha256"]
            and v["build"]
            == r["buildSha256"]
            == jobs["adaptive/final"]["result"]["build"]
            and v["wall_s"] >= item["status"]["end_to_end_s"],
            "bad scout",
        )
        close(v["score"], score_short(r["schedule"]["curve"]))
        close(v["prefix"], r["gpu"]["sb_ev"])
        pair, why = propose("adaptive", history)
        check(
            item["proposal"]["pair"] == list(pair) == v["pair"]
            and why["rule"] == item["proposal"]["how"]["rule"],
            "not feedback",
        )
        for k, q in why.items():
            if k != "rule":
                close(q, item["proposal"]["how"][k])
        if i <= PREFIX:
            ref = jobs[f"adaptive/probe-{i:02}"]
            check(ref["result"]["input"] == v["input"], "prefix mismatch")
            prior = ref["receipt"]["schedule"]["curve"][0]
            for metric in ("sb_ev", "bb_ev", "sb_br", "bb_br"):
                close(prior[metric], r["gpu"][metric], 1e-7)
        history.append(v)
        trace.append(
            dict(
                step=i,
                menu=prices(v["pair"]),
                small=pair[0],
                large=pair[1],
                score=v["score"],
                nodes=r["publicNodes"],
                EV=item["audit"]["sb_ev"],
                L=-item["audit"]["bb_br"],
                U=item["audit"]["sb_br"],
                half_pct=item["audit"]["half_pct"],
                selected=v["pair"] == chosen["pair"],
                elapsed_s=v["wall_s"],
                local_MiB=r["memory"]["local_peak"] / MIB,
            )
        )
    job(root, raw[-1], cfg, THIRD)
    fast = raw[-1]["result"]
    p = choose(history)
    check(list(p) == fast["pair"] == chosen["pair"], "wrong shortlist")
    best = next(h for h in history if h["pair"] == list(p))
    check(best["input"] == fast["input"], "not retrained under same rules")
    close(best["prefix"], raw[-1]["receipt"]["schedule"]["curve"][0]["sb_ev"], 1e-7)
    check(
        sum(x["wall_s"] for x in history)
        <= chosen["screen_s"]
        <= short["screenSeconds"]
        and fast["wall_s"] <= chosen["validation_s"] <= cfg["validationSeconds"]
        and chosen["screen_s"] + chosen["validation_s"]
        <= control["clock"]["short"]["seconds"]
        and control["common_s"] <= cfg["commonSeconds"],
        "time cap",
    )
    shape(data["preflight"], control["shape"])
    check(
        control["manifests"] == [*long["manifests"], fast["manifest"]], "joint identity"
    )
    check(
        control["shape"]["prices"]
        == sorted({a for x in control["results"] for a in x["pair"]}),
        "union menu",
    )
    normal = jobs["adaptive/final"]["result"]
    repeats = next(
        (
            v
            for k, v in jobs.items()
            if k.endswith("/final") and v["result"]["input"] == fast["input"]
        ),
        None,
    )
    rows = []
    for i, k in enumerate(short["order"]):
        res = fast if k == "short" else jobs[k + "/final"]["result"]
        q = control["results"][i]
        check(
            res["pair"] == q["pair"] and res["manifest"] == control["manifests"][i],
            "membership",
        )
        close(q["lower"], res["lower"], 1e-8)
        close(q["upper"], control["results"][0]["upper"])
        close(q["half_pct"], (q["upper"] - q["lower"]) * 10)
        if k != "short":
            check(control["clock"][k] == long["clock"][k], "clock drift")
        elapsed = control["charges_s"][k]
        close(elapsed, control["clock"][k]["seconds"] + control["common_s"])
        check(elapsed <= cfg["budgetSeconds"], "joint cap")
        if k not in ("adaptive", "short"):
            continue
        related = (
            raw
            if k == "short"
            else [v for name, v in jobs.items() if name.startswith("adaptive/")]
        )
        rows.append(
            dict(
                board=THIRD,
                rounds=64 if k == "short" else 128,
                menu=prices(res["pair"]),
                screen_and_start_s=control["clock"][k]["seconds"] - res["wall_s"],
                final_s=res["wall_s"],
                common_s=control["common_s"],
                charged_s=elapsed,
                nodes=res["shape"]["nodes"],
                peak_MiB=max(x["receipt"]["memory"]["local_peak"] for x in related)
                / MIB,
                EV=res["ev"]["sb_ev"],
                L=res["lower"],
                U=res["upper"],
                half_pct=res["ev"]["half_pct"],
                joint_half_pct=q["half_pct"],
                **comparison(res, normal),
                **duplicate_trial(raw[-1], repeats if k == "short" else None),
            )
        )
    return rows, trace


def derive(root, long_data, out):
    rows, trace = verify(root, long_data)
    out.mkdir(exist_ok=False, parents=True)
    table(out / "routes.csv", rows)
    table(out / "steps.csv", trace)
    print("128 vs 64 seconds", *[round(x["charged_s"], 2) for x in rows])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("transfer_data", type=Path)
    p.add_argument("evidence", type=Path)
    p.add_argument("tables", type=Path)
    p.add_argument(
        "--export", nargs=3, metavar=("FAST_RUN", "TRANSFER_RUN", "REFERENCE")
    )
    a = p.parse_args()
    if a.export:
        f, t, z = a.export
        export(safe_home(f), safe_home(t), Path(z), a.evidence)
    derive(a.evidence, a.transfer_data, a.tables)
