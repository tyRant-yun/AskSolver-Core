"""Export and independently replay P1-T. Reused P1 jobs are referenced by ID."""

import argparse
import json
from pathlib import Path
from transfer import (
    ROUTES,
    THIRD,
    TRANSFER,
    TRANSFER_PIN,
    verify_spec,
    DEV,
    HOLDOUT,
    read,
    write,
    check,
    safe_home,
    reference,
    profile,
    build_input,
    digest,
)
from evidence import collect, receipt, safe_json, seal
from menus import table
from search import TRIALS, propose, choose
from tables import comparison, diagnostic, prices
from verify_pair import close, job, shape, verify
from game import MIB


def export(primary, home, target, source, out):
    out.mkdir(exist_ok=False, parents=True)
    ids = set()
    for b in (HOLDOUT, THIRD):
        spot, _ = reference(source, b)
        d = target / b
        sub = out / b
        sub.mkdir()
        run = read(d / "result.json")
        pre = read(d / "preflight.json")
        ids.add(pre["device"]["uuid"])
        check(
            pre["inputSha256"] == digest(d / "joint-input.json")
            and read(d / "joint-input.json")
            == build_input(spot, profile(run["shape"]["prices"])),
            "wrong joint input",
        )
        fresh = {}
        for k, x in run["clock"].items():
            if x["origin"] == "P1":
                ids.add(read(home / x["job"] / "receipt.json")["device"]["uuid"])
                continue
            if k == "adaptive":
                for i in range(TRIALS):
                    key = f"adaptive/probe-{i + 1:02}"
                    fresh[key] = d / key
            fresh[k + "/final"] = d / k / "final"
        for f in sorted((d / "audit").glob("*/done.json")):
            fresh["audit/" + f.parent.name] = f.parent
        with (sub / "jobs.jsonl").open("x", encoding="utf8", newline="\n") as fp:
            for k, p in fresh.items():
                row = collect(p, sub, k, ids)
                check(
                    read(p / "input.json")
                    == build_input(spot, profile(row["result"]["pair"])),
                    "wrong case",
                )
                fp.write(safe_json(row) + "\n")
        data = dict(
            parent=digest(primary / "sha256.json"),
            run=run,
            preflight=receipt(pre),
            proposals=[
                read(p) for p in sorted((d / "adaptive").glob("proposal-*.json"))
            ],
        )
        safe_json(data)
        write(sub / "control.json", data)
    check(len(ids) == 1, "device changed across transfer")
    seal(out)


def reproduce(primary, source, out):
    cfg = verify_spec()
    core = verify(primary)
    check(
        read(source / "sha256.json")
        == {
            p.relative_to(source).as_posix(): digest(p)
            for p in source.rglob("*")
            if p.is_file() and p != source / "sha256.json"
        },
        "P1-T data drift",
    )
    dev = core[DEV][1]["adaptive/final"]["result"]
    check(tuple(dev["pair"]) == TRANSFER, "T changed")
    rows, events, misses = [], [], []
    for b in (HOLDOUT, THIRD):
        sub = source / b
        data = read(sub / "control.json")
        c = data["run"]
        check(
            c["board"] == b
            and c["settings"] == TRANSFER_PIN
            and data["parent"] == digest(primary / "sha256.json"),
            "bad transfer identity",
        )
        shape(data["preflight"], c["shape"])
        items = [
            json.loads(s)
            for s in (sub / "jobs.jsonl").read_text(encoding="utf8").splitlines()
        ]
        jobs = {v["label"]: v for v in items}
        check(len(jobs) == len(items), "duplicate job")
        for v in items:
            job(sub, v, cfg, b)
            check(
                v["result"]["build"] == dev["build"]
                and v["result"]["shape"]["hands"] == c["shape"]["hands"],
                "T build or width",
            )
        final = {}
        used = set()
        for k in ROUTES:
            info = c["clock"][k]
            where = info["job"]
            check(where.startswith(b + "/"), "wrong board")
            key = where.split("/", 1)[1]
            if info["origin"] == "P1":
                check(
                    b == HOLDOUT and (k == "transfer" or key == k + "/final"),
                    "invalid P1 reuse",
                )
                x = core[b][1][key]["result"]
                if k != "transfer":
                    close(info["seconds"], core[b][0]["completed"]["arms_s"][k])
            else:
                check(key == k + "/final", "wrong arm")
                x = jobs[key]["result"]
                used.add(key)
                if k != "adaptive":
                    check(
                        x["wall_s"] <= info["seconds"] <= cfg["validationSeconds"],
                        "direct cost",
                    )
            final[k] = x
        check(
            tuple(final["fixed"]["pair"]) == tuple(cfg["fixed"])
            and tuple(final["transfer"]["pair"]) == TRANSFER,
            "wrong transferred price",
        )
        check(
            c["shape"]["prices"]
            == sorted({a for f in final.values() for a in f["pair"]}),
            "wrong price union",
        )
        if b == THIRD:
            history = []
            check(len(data["proposals"]) == TRIALS, "incomplete adaptive search")
            deep = {tuple(x["pair"]): x for x in final.values()}
            for k, v in jobs.items():
                if k.startswith("audit/"):
                    y = v["result"]
                    deep[tuple(y["pair"])] = y
            for i, p in enumerate(data["proposals"], 1):
                key = f"adaptive/probe-{i:02}"
                used.add(key)
                x = jobs[key]["result"]
                pair, why = propose("adaptive", history)
                check(
                    p["pair"] == x["pair"] == list(pair)
                    and p["how"]["rule"] == why["rule"],
                    "proposal replay",
                )
                for field, value in why.items():
                    if field != "rule":
                        close(p["how"][field], value)
                history.append(x)
                other = deep.get(pair)
                if other is not None:
                    check(x["input"] == other["input"], "changed T finalist or audit")
                    close(x["score"], other["score"], 1e-7)
                    if other["phase"] == "holdback":
                        used.add(f"audit/{pair[0]}-{pair[1]}")
                events.append(
                    dict(
                        board=b,
                        step=i,
                        menu=prices(pair),
                        small=pair[0],
                        large=pair[1],
                        score=x["score"],
                        trial_s=x["wall_s"],
                        selected=list(pair) == final["adaptive"]["pair"],
                        L=other and other["lower"],
                        U=other and other["upper"],
                        ev=other and other["ev"]["sb_ev"],
                    )
                )
            pick = choose(history)
            check(list(pick) == final["adaptive"]["pair"], "mis-selected")
            misses.append(dict(board=b, **diagnostic(history, pick, deep)))
            spent = c["clock"]["adaptive"]["seconds"] - final["adaptive"]["wall_s"]
            check(
                sum(x["wall_s"] for x in history) <= spent <= cfg["screenSeconds"],
                "screen timing",
            )
        check(set(jobs) == used, "unexpected additional job")
        for i, k in enumerate(ROUTES):
            x = final[k]
            info = c["clock"][k]
            common = c["results"][i]
            check(
                common["pair"] == x["pair"] and c["manifests"][i] == x["manifest"],
                "wrong joint strategy",
            )
            close(x["lower"], common["lower"], 1e-8)
            close(common["upper"], c["results"][0]["upper"])
            close(common["half_pct"], (common["upper"] - common["lower"]) * 10)
            close(c["charges_s"][k], info["seconds"] + c["common_s"])
            check(
                c["charges_s"][k] <= cfg["budgetSeconds"]
                and c["common_s"] <= cfg["commonSeconds"],
                "budget",
            )
            rel = comparison(x, final["transfer"])
            costs = c["charges_s"][k]
            primary_arm = core[HOLDOUT][1] if b == HOLDOUT else jobs
            trials = (
                [
                    z["result"]
                    for j, z in primary_arm.items()
                    if j.startswith("adaptive/probe-")
                ]
                if k == "adaptive"
                else []
            )
            rows.append(
                dict(
                    board=b,
                    route=k,
                    origin=info["origin"],
                    menu=prices(x["pair"]),
                    nodes=x["shape"]["nodes"],
                    final_MiB=x["local_peak"] / MIB,
                    route_MiB=max(z["local_peak"] for z in [*trials, x]) / MIB,
                    EV=x["ev"]["sb_ev"],
                    L=x["lower"],
                    U=x["upper"],
                    same_half_pct=x["ev"]["half_pct"],
                    common_ev=common["sb_ev"],
                    common_ip_br=common["upper"],
                    common_half_pct=common["half_pct"],
                    joint_nodes=c["shape"]["nodes"],
                    joint_MiB=c["shape"]["admissionBytes"] / MIB,
                    joint_status=data["preflight"].get(
                        "code", data["preflight"].get("admission")
                    ),
                    trials=len(trials),
                    final_s=x["wall_s"],
                    common_s=c["common_s"],
                    charged_s=costs,
                    vs_transfer_s=costs - c["charges_s"]["transfer"],
                    vs_fixed_floor=x["lower"] - final["fixed"]["lower"],
                    **{f"vs_transfer_{a}": v for a, v in rel.items()},
                )
            )
        print(
            b, "incremental wall", round(c["incremental_s"], 1), "fresh jobs", len(jobs)
        )
    out.mkdir(exist_ok=False, parents=True)
    for name, data in zip(
        ("routes", "steps", "misses"), (rows, events, misses), strict=True
    ):
        table(out / (name + ".csv"), data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("primary", type=Path, help="public P1 evidence")
    p.add_argument("evidence", type=Path, help="P1-T evidence")
    p.add_argument("tables", type=Path)
    p.add_argument(
        "--export", nargs=3, metavar=("PRIMARY_RUN", "TRANSFER_RUN", "REFERENCE")
    )
    a = p.parse_args()
    if a.export:
        x, y, z = a.export
        export(a.primary, safe_home(x), safe_home(y), Path(z), a.evidence)
    reproduce(a.primary, a.evidence, a.tables)
