"""Cold, single-job time to verified solution. Explicit synthetic Qs9s4h input."""
import argparse
from math import isfinite
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "w2"))
from bench import check_proof, verified, synthetic, board, check, runner, schedule
from compare import profile, G, read, write, snapshot, digest
from check import TARGET

POINTS = [64,96,128,160,192,224,256,288,320,384,448,512,576,640,704,768]


def run(out, target, gamma=2):
    runner.env()
    from seal import record
    from game import DCFR
    from ledger import timings

    base = verified(TARGET/"v01-checked.json")
    new = check_proof(TARGET/"w2-proof.json", base)
    os.environ.update(W2_MODE="new", W2_SHA_base=base, W2_SHA_new=new)
    runner.WORKER = HERE.parent/"w2"
    if gamma == 3:
        import reader
        from w3_discount import ALGORITHM
        DCFR = reader.DCFR = ALGORITHM
        runner.WORKER = HERE
    else:
        check(gamma == 2, "unsupported discount")
    check(not out.exists() and shutil.disk_usage(out.parent).free > 6<<30, "fresh path and space")
    spot, config = synthetic(board(), 671, 451), profile(*G)
    plan = schedule(POINTS[-1], POINTS[:-1], target)
    before = snapshot()
    print("start",out,target,before,flush=True)
    start = perf_counter()
    audit,_,s = runner.solve(out, spot, config, plan, exploratory=True, workers=4,
                             timeout=600, cancel=out/"STOP")
    q = perf_counter()
    root = runner.worker(["query",out/"policy.rlp","[]","--manifest",s["manifestSha256"]],
                         out/"root.json")
    page = root["page"]
    check(root["manifestSha256"] == s["manifestSha256"] and page["kind"]=="decision"
          and page["actor"] == 0 and len(page["rows"])==100, "missing root")
    for i,row in enumerate(page["rows"]):
        p = row["strategy"]
        check(i==row["index"] and len(p)==len(page["actions"]) and
              all(isfinite(v) and 0<=v<=1 for v in p) and abs(sum(p)-1)<1e-6, "invalid root")
    end = perf_counter()
    r, t = read(out/"receipt.json"), read(out/"timeline.json")
    runner.validate(out,spot,config,plan,exploratory=True)
    sig = record(out)
    curve = r["schedule"]["curve"]
    check(r["algorithm"]==DCFR and t["graph"]["entries"]=={"new":[882,889056]} and
          [x["rounds"] for x in curve]==POINTS[:len(curve)] and
          all(c["half_pct"]>target for c in curve[:-1]),"backend or schedule")
    hit = 0 <= curve[-1]["half_pct"] <= target
    check((hit and s["stop"]=="gpu-checkpoint-target") or
          (not hit and s["stop"]=="iteration-limit" and s["iterations"]==POINTS[-1]),"stop")
    passed = hit and 0<=audit["half_pct"]<=target
    metrics = dict(target_pct=target, solve_s=s["end_to_end_s"], query_s=end-q, tts_s=end-start,
                   passed=passed, train_s=r["gpu"]["train_s"], rounds=s["iterations"],
                   half_pct=audit["half_pct"], strategy=sig["strategySha256"], pre=before,
                   post=snapshot(), peak_MiB=s["localPeak"]/2**20, peak_C=r["memory"]["peak_temp"],
                   stop=s["stop"], algorithm=r["algorithm"], input_sha256=s["inputSha256"],
                   kernel=new, launcher=digest(Path(__file__)), worker=digest(runner.WORKER/"worker.py"),
                   phases=timings(dict(status=s, receipt=r, audit=audit), t))
    write(out/"tts.json",metrics)
    print(metrics,flush=True)
    if not passed:
        raise SystemExit("quality target not verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--target",type=float,required=True,choices=[.5,.1,.03])
    p.add_argument("--gamma",type=int,choices=[2,3],default=2)
    a = p.parse_args()
    run(a.out, a.target, a.gamma)
