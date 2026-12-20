"""Independent 12-round CUPTI diagnosis or a paired 32-round fused comparison."""
import argparse
import os
from pathlib import Path
from shutil import disk_usage
from statistics import mean
from check import board, HERE, TARGET, IMAGE, SOURCE, verified, synthetic, digest, check, write
from compare import G, profile, schedule, runner, read, snapshot, TILE_SHA256


def check_proof(path, base):
    p = read(path)
    check(p["reference"] == TILE_SHA256 and p["base"] == base and
          p["source"] == digest(SOURCE) and p["new"] == digest(IMAGE) != base,
          "unverified W2 image")
    widths = [(420,337),(1,2),(3,31),(32,33),(63,65),(256,257),(1023,1024),(1176,1176),
              (671,451),(671,672),(512,513),(1176,1176)]
    for c, (a,b,s) in zip(p["cases"], ((w[s], w[1-s], s) for w in widths for s in (0,1)), strict=True):
        check((c["hero"], c["opponent"], c["seat"]) == (a,b,s)
              and c["rows"] == 1176 and c["matched_floats"] == 1176*a and c["cpu_values"] > 0,
              "incomplete W2 differential")
    return p["new"]


def run(args):
    runner.env()
    from seal import record
    from ledger import timings
    from kernels import activities

    out = args.out
    spot, config = synthetic(board(), 671, 451), profile(*G)
    base = verified(args.proof)
    os.environ["W2_SHA_base"] = base
    new = check_proof(args.candidate, base) if args.candidate else None
    if new:
        os.environ["W2_SHA_new"] = new
    if args.trace:
        names, plan = ("trace",), schedule(12)
    else:
        check(new, "comparison requires a candidate proof")
        names, plan = ("A1","B1","B2","A2"), schedule(32, [16])
    runner.WORKER = HERE
    out.mkdir(parents=True, exist_ok=False)
    write(out/"plan.json", dict(order=names, spot=spot, profile=config, schedule=plan,
          base=base, new=new, harness={p.name:digest(p) for p in HERE.glob("*.py")}))
    prior, stats = None, []
    for name in names:
        mode = ("trace-new" if new else "trace") if args.trace else ("base" if name.startswith("A") else "new")
        os.environ["W2_MODE"] = mode
        folder = out/name
        check(disk_usage(out).free > 6<<30, "disk reserve")
        before = snapshot()
        print(name, mode, before, flush=True)
        audit, _, status = runner.solve(folder, spot, config, plan, exploratory=True,
                                        timeout=180, cancel=out/"STOP")
        runner.validate(folder, spot, config, plan, exploratory=True)
        receipt, t = read(folder/"receipt.json"), read(folder/"timeline.json")
        sig = record(folder)
        curve = receipt["schedule"]["curve"]
        check([c["rounds"] for c in curve] == ([12] if args.trace else [16,32])
              and status["stop"] == "iteration-limit" and t["graph"]["nodes_per_round"] == 5229,
              "schedule or graph changed")
        key = (status["inputSha256"], receipt["device"]["uuid"], receipt["algorithm"],
               sig["banks"], [[c[k] for k in ("bb_ev","sb_ev","bb_br","sb_br","half_pct")]
                              for c in [*curve, audit]])
        if prior is None:
            prior = key
        check(key == prior, "strategy, input, device or evaluation changed")
        phases = timings(dict(status=status, receipt=receipt, audit=audit), t)
        row = dict(name=name, backend=mode, pre=before, post=snapshot(), nodes=status["nodes"],
                   train_s=receipt["gpu"]["train_s"], e2e_s=status["end_to_end_s"],
                   strategy=sig["strategySha256"], build=receipt["buildSha256"],
                   half_pct=audit["half_pct"], entries=t["graph"]["entries"], phases=phases,
                   peak_C=receipt["memory"]["peak_temp"], peak_MiB=status["localPeak"]/2**20)
        print(name, row["train_s"], row["e2e_s"], flush=True)
        if args.trace:
            summary, detail = activities(folder/"activity.csv", t)
            write(out/"kernels.json", dict(summary=summary, detail=detail))
            print(summary, detail[:4])
        write(folder/"metrics.json", row)
        stats.append(row)
    if not args.trace:
        a,b,c,d = stats
        check(a["build"] == d["build"] != b["build"] == c["build"], "build identity")
        for field in ("train_s","e2e_s"):
            old, new = mean([a[field],d[field]]), mean([b[field],c[field]])
            print(field, old, new, 100*(1-new/old))
    write(out/"summary.json", stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--proof", type=Path, required=True)
    p.add_argument("--trace", action="store_true")
    p.add_argument("--candidate", type=Path)
    run(p.parse_args())
