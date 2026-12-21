"""P1-6: sixth-step nomination and cost replay on the predeclared third flop."""

import argparse
import json
from pathlib import Path
from time import perf_counter as now

from transfer import THIRD, ROUTES, compare, verify_spec
from evidence import collect, receipt, safe_json, seal
from measure import HERE, check, digest, read, reference, safe_home, solve_one, write
from search import propose, score
from tables import comparison
from verify_pair import close, job, shape
from menus import build_input, table
from spot import profile
from game import MIB

STEPS = 6
PROTOCOL = "d035f88de3ef48c717e945cfa941ad40c8c549de82a8bd8a3abaeb747e7a17f6"


def decision(read_trial):
    """This callback is only ever asked for numbers 1 through 6."""
    check(digest(HERE / "PREFIX.zh-CN.md") == PROTOCOL, "prefix protocol drift")
    history = []
    for i in range(1, STEPS + 1):
        x = read_trial(i)
        pair, _ = propose("adaptive", history)
        check(list(pair) == x["pair"] and x["phase"] == "screen", "different prefix")
        history.append(x)
    top = max(history, key=lambda r: r["score"])
    return dict(
        pair=top["pair"],
        input=top["input"],
        step=history.index(top) + 1,
        protocol=PROTOCOL,
        scores=[x["score"] for x in history],
    )


def select(folder):
    def get(i):
        d = folder / "adaptive" / f"probe-{i:02}"
        r = read(d / "result.json")
        close(r["score"], score(read(d / "receipt.json")["schedule"]["curve"]))
        return r

    return decision(get)


def donor(d, pick, short):
    a, b = pick["pair"]
    keys = [(k + "/final", d / k / "final") for k in ROUTES]
    keys.append((f"audit/{a}-{b}", d / "audit" / f"{a}-{b}"))
    if short:
        keys.append(("short/final", short / "final"))
    for label, folder in keys:
        if (folder / "result.json").is_file() and read(folder / "result.json")[
            "input"
        ] == pick["input"]:
            return label, folder
    return "prefix/final", None


def run(t_home, out, source, short, cold):
    tic = now()
    d = t_home / THIRD
    pick = select(d)
    print("prefix pick", pick, flush=True)
    # No late trials or validation budget can alter the price nomination.
    label, folder = donor(d, pick, short)
    print("policy source", label, flush=True)
    if out is None:
        return
    check(cold or folder, "new cold solve required")
    out.mkdir(exist_ok=False, parents=True)
    write(out / "decision.json", pick)
    cfg = verify_spec()
    if folder is None:
        folder = out / "final"
        solve_one(
            folder,
            reference(source, THIRD)[0],
            tuple(pick["pair"]),
            cfg,
            "validation",
            out / "STOP",
            now() + cfg["validationSeconds"],
        )
    paths = [d / k / "final" for k in ROUTES]
    final = read(folder / "result.json")
    check(final["input"] == pick["input"], "not the selected game")
    prior = read(d / "result.json")
    eight = prior["clock"]["adaptive"]["seconds"]
    omitted = sum(
        read(d / "adaptive" / f"probe-{i:02}" / "result.json")["wall_s"] for i in (7, 8)
    )
    estimate = (
        eight - omitted - read(paths[-1] / "result.json")["wall_s"] + final["wall_s"]
    )
    clock = dict(prior["clock"], prefix=dict(seconds=estimate))
    result = compare([*paths, folder], source, out, THIRD, clock, None)
    check(result["manifests"][:-1] == prior["manifests"], "transfer sources changed")
    result.update(incremental_s=now() - tic, origin=label, clock=clock)
    write(out / "summary.json", result)
    print("estimated six vs measured eight", result["charges_s"])


def export(t_home, home, source, short, target):
    d = t_home / THIRD
    pick = read(home / "decision.json")
    check(pick == select(d), "selection changed")
    origin, folder = donor(d, pick, short)
    folder = folder or home / "final"
    control = read(home / "summary.json")
    pre = read(home / "preflight.json")
    spot = reference(source, THIRD)[0]
    check(
        control["origin"] == origin
        and read(home / "joint-input.json")
        == build_input(spot, profile(control["shape"]["prices"]))
        and pre["inputSha256"] == digest(home / "joint-input.json")
        and read(folder / "input.json") == build_input(spot, profile(pick["pair"])),
        "game identity",
    )
    target.mkdir(exist_ok=False, parents=True)
    ids = {pre["device"]["uuid"], read(d / "preflight.json")["device"]["uuid"]}
    item = collect(folder, target, origin, ids)
    check(len(ids) == 1, "wrong device")
    q = dict(decision=pick, summary=control, preflight=receipt(pre), selected=item)
    safe_json(q)
    write(target / "case.json", q)
    seal(target)


def derive(root, long_data, fast_data, out):
    cfg = verify_spec()
    check(
        read(root / "sha256.json")
        == {
            p.name: digest(p)
            for p in root.iterdir()
            if p.name != "sha256.json" and p.is_file()
        },
        "prefix data drift",
    )
    data = read(root / "case.json")
    safe_json(data)
    control, final = data["summary"], data["selected"]
    job(root, final, cfg, THIRD)
    a = final["result"]
    prior = read(long_data / THIRD / "control.json")["run"]
    jobs = {
        r["label"]: r
        for r in map(
            json.loads,
            (long_data / THIRD / "jobs.jsonl").read_text(encoding="utf8").splitlines(),
        )
    }
    trials = [jobs[f"adaptive/probe-{i:02}"]["result"] for i in range(1, 9)]
    pick = decision(lambda i: trials[i - 1])
    check(
        data["decision"] == pick
        and a["pair"] == pick["pair"]
        and a["input"] == pick["input"],
        "wrong chosen game",
    )
    close(pick["scores"][pick["step"] - 1], a["score"], 1e-7)
    normal = jobs["adaptive/final"]["result"]
    check(
        a["build"] == normal["build"] and control["origin"] == final["label"],
        "wrong source",
    )
    if fast_data and (fast_data / "jobs.jsonl").exists():
        jobs["short/final"] = json.loads(
            (fast_data / "jobs.jsonl").read_text(encoding="utf8").splitlines()[-1]
        )
    order = [k + "/final" for k in ROUTES] + [
        "audit/%d-%d" % tuple(a["pair"]),
        "short/final",
    ]
    first = next(
        (k for k in order if k in jobs and jobs[k]["result"]["input"] == a["input"]),
        None,
    )
    if first:
        check(
            first == final["label"] and jobs[first]["result"] == a, "donor precedence"
        )
    else:
        check(final["label"] == "prefix/final", "missing donor")
    shape(data["preflight"], control["shape"])
    check(
        control["manifests"] == [*prior["manifests"], a["manifest"]]
        and control["common_s"] <= cfg["commonSeconds"]
        and control["incremental_s"] >= control["common_s"]
        and control["shape"]["prices"]
        == sorted({z for r in control["results"] for z in r["pair"]}),
        "joint membership",
    )
    base = prior["clock"]["adaptive"]["seconds"]
    omitted = sum(r["wall_s"] for r in trials[STEPS:])
    early = base - omitted - normal["wall_s"]
    check(
        sum(r["wall_s"] for r in trials[:STEPS]) <= early <= cfg["screenSeconds"]
        and a["wall_s"] <= cfg["validationSeconds"],
        "prefix cost",
    )
    rows = []
    for i, k in enumerate((*ROUTES, "prefix")):
        x = a if k == "prefix" else jobs[k + "/final"]["result"]
        q = control["results"][i]
        check(
            x["pair"] == q["pair"] and x["manifest"] == control["manifests"][i],
            "projection",
        )
        close(x["lower"], q["lower"], 1e-8)
        close(q["upper"], control["results"][0]["upper"])
        close(q["half_pct"], 10 * (q["upper"] - q["lower"]))
        amt = early + x["wall_s"] if k == "prefix" else prior["clock"][k]["seconds"]
        close(control["clock"][k]["seconds"], amt)
        close(control["charges_s"][k], amt + control["common_s"])
        check(control["charges_s"][k] <= cfg["budgetSeconds"], "budget")
        if i < 2:
            continue
        n = 6 if k == "prefix" else 8
        rows.append(
            dict(
                board=THIRD,
                trials=n,
                estimated_cost=(n == 6),
                small=x["pair"][0],
                large=x["pair"][1],
                source=control["origin"] if n == 6 else "adaptive/final",
                nodes=x["shape"]["nodes"],
                screen_and_start_s=amt - x["wall_s"],
                final_s=x["wall_s"],
                common_s=control["common_s"],
                charged_s=control["charges_s"][k],
                peak_MiB=max(z["local_peak"] for z in [x, *trials[:n]]) / MIB,
                EV=x["ev"]["sb_ev"],
                L=x["lower"],
                U=x["upper"],
                half_pct=x["ev"]["half_pct"],
                joint_half_pct=q["half_pct"],
                **comparison(x, normal),
            )
        )
    out.mkdir(exist_ok=False, parents=True)
    table(out / "routes.csv", rows)
    print("Six-trial prefix cost replay verified.", control["origin"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("plan", "run", "export"))
    p.add_argument("transfer", type=safe_home)
    p.add_argument("home", nargs="?", type=safe_home)
    p.add_argument("source", nargs="?", type=Path)
    p.add_argument("--short", type=safe_home)
    p.add_argument(
        "--cold",
        action="store_true",
        help="admit one new 640-round price pair if necessary",
    )
    p.add_argument("--results", type=Path, default=HERE / "results")
    args = p.parse_args()
    if args.mode == "plan":
        run(args.transfer, None, None, args.short, False)
    elif not args.home or not args.source:
        p.error("provide the output directory and private reference")
    elif args.mode == "run":
        run(args.transfer, args.home, args.source, args.short, args.cold)
    else:
        target = args.results / "prefix"
        export(args.transfer, args.home, args.source, args.short, target / "evidence")
        derive(
            target / "evidence",
            args.results / "transfer/evidence",
            args.results / "fast/evidence",
            target / "tables",
        )
