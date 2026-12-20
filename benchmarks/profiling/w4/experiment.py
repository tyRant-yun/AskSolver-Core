"""Run isolated W4 pilots. Fixed-work equivalence is required before full reach TTS."""
import argparse
import os
from pathlib import Path
from shutil import disk_usage
from time import perf_counter
from statistics import mean

from paired import tts, HERE, POINTS
from tts import runner, TARGET, read, write, check, digest, schedule, snapshot
from verify_tts import first_hit, quality, query, timing, timeline


def configure(mode):
    runner.env()
    base = tts.verified(TARGET/"v01-checked.json")
    new = tts.check_proof(TARGET/"w2-proof.json", base)
    os.environ.update(W2_MODE="new", W2_SHA_base=base, W2_SHA_new=new, W4_MODE=mode)
    runner.WORKER = HERE.parent/"w2" if mode == "base" else HERE
    import reader
    if mode.startswith("reach"):
        from differential import PTX, SOURCE, REFERENCE, image, sha256, ARITIES
        p = read(TARGET/"w4-proof.json")
        check(p["reference"] == sha256(image(REFERENCE)).hexdigest()
              and p["candidate"] == digest(PTX) and p["source"] == digest(SOURCE)
              and p["arities"] == ARITIES and [c["width"] for c in p["cases"]] == [451,671]
              and all(c["matched"] == c["width"]*72 and c["parents"]==18 for c in p["cases"]),
              "unverified reach differential")
        os.environ["W4_REACH_SHA"] = p["candidate"]
    if mode == "quartic":
        from w4_discount import ALGORITHM
        reader.DCFR = ALGORITHM
    elif mode == "reach-cubic":
        from w3_discount import ALGORITHM
        reader.DCFR = ALGORITHM
    return new, reader.DCFR


def run(folder, mode, fixed):
    new, algorithm = configure(mode)
    from seal import record
    from ledger import timings
    spot, config = tts.synthetic(tts.board(), 671, 451), tts.profile(*tts.G)
    points = [16,32] if fixed else POINTS
    plan = schedule(points[-1], points[:-1], None if fixed else 0.1)
    check(not folder.exists() and disk_usage(folder.parent).free > 6<<30, "fresh path and space")
    before = snapshot()
    print(folder, mode, before, flush=True)
    start = perf_counter()
    audit,_,s = runner.solve(folder, spot, config, plan, exploratory=True, workers=4,
                             timeout=600, cancel=folder/"STOP")
    q = perf_counter()
    if not fixed:
        page = runner.worker(["query",folder/"policy.rlp","[]","--manifest",s["manifestSha256"]],
                             folder/"root.json")
        query(page, s["manifestSha256"], (folder/"input.json").read_bytes())
    end = perf_counter()
    runner.validate(folder, spot, config, plan, exploratory=True)
    sig = record(folder)
    r, t = read(folder/"receipt.json"), read(folder/"timeline.json")
    curve = r["schedule"]["curve"]
    rounds = [x["rounds"] for x in curve]
    check(t["graph"]["entries"] == {"new":[882,889056]} and r["algorithm"] == algorithm
          and r["gpu"] == curve[-1] and s["iterations"] == rounds[-1]
          and s["stop"] == r["stopReason"], "backend, schedule or final receipt")
    timeline(t, rounds, r)
    fp64 = quality(audit, curve[-1])
    row = dict(mode=mode, train_s=r["gpu"]["train_s"], rounds=s["iterations"],
               half_pct=audit["half_pct"], strategy=sig["strategySha256"], pre=before,
               post=snapshot(), peak_MiB=s["localPeak"]/2**20, peak_C=r["memory"]["peak_temp"],
               stop=s["stop"], algorithm=algorithm, input_sha256=s["inputSha256"],
               kernel=new, launcher=digest(Path(__file__)), worker=digest(runner.WORKER/"worker.py"),
               build=r["buildSha256"], solve_s=s["end_to_end_s"],
               phases=timings(dict(status=s, receipt=r, audit=audit), t))
    if mode.startswith("reach"):
        row["reach"] = read(folder/"reach.json")
        check(row["reach"]["sha256"] == os.environ["W4_REACH_SHA"], "unbound reach graph")
    if fixed:
        check(rounds==points and s["stop"]=="iteration-limit", "fixed-work schedule")
        write(folder/"metrics.json",row)
    else:
        hit = first_hit(curve, .1, s["stop"], points)
        row.update(target_pct=.1, query_s=end-q, tts_s=end-start, passed=hit is not None and fp64<=.1)
        timing(row,s,audit)
        write(folder/"tts.json",row)
        if not row["passed"]:
            raise SystemExit("target missed")
    print(row["rounds"], row["half_pct"], row["train_s"], row.get("tts_s"), flush=True)
    return row, r, audit, sig


def fixed_work(out):
    out.mkdir(exist_ok=False)
    rows = []
    for name in ("A1","B1","B2","A2"):
        row,r,audit,sig = run(out/name, "base" if name[0]=="A" else "reach", True)
        values = [[x[k] for k in ("bb_ev","sb_ev","bb_br","sb_br","half_pct")]
                  for x in [*r["schedule"]["curve"],audit]]
        key = (row["input_sha256"], r["device"]["uuid"], row["algorithm"], sig["banks"], values)
        if not rows:
            reference = key
        check(reference == key, "policy or value differential failed")
        rows.append(row)
    a,b,c,d = rows
    check(a["build"]==d["build"]!=b["build"]==c["build"], "variant identity")
    saved = 100*(1-mean((b["train_s"],c["train_s"]))/mean((a["train_s"],d["train_s"])))
    write(out/"summary.json",dict(rows=rows, saved_pct=saved))
    print("fixed work train saved %", saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["quartic","fixed","reach","reach-cubic"])
    p.add_argument("out", type=Path)
    p.add_argument("--proof", type=Path)
    a = p.parse_args()
    if a.mode == "fixed":
        fixed_work(a.out)
    else:
        if a.mode.startswith("reach"):
            from w4_reach import PTX
            check(a.proof and read(a.proof)["saved_pct"]>0 and
                  all(read(a.proof)["rows"][i]["reach"]["sha256"] == digest(PTX) for i in (1,2)),
                  "requires a winning reach comparison")
        run(a.out, a.mode, False)
