"""Recheck local manifests, then export only public fields and synthetic inputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from root_review import inspect as inspect_root

FIELDS = ("bb_br","sb_br","bb_ev","sb_ev","half_pct")
PHASES = ("preflight_s","tree_s","rank_s","setup_s","h2d_s","training_s","checkpoint_s",
          "export_s","validate_s","audit_s","other_s")


def take(record, keys):
    return {k:record[k] for k in keys}


def export(src, out, extras=()):
    profiling = src/"benchmarks/profiling"
    sys.path.insert(0, str(profiling))
    import w4_pairs as qa
    from verify_tts import timing, timeline, quality
    from verify_wide import policy
    from menus import read, digest, check
    from telemetry import confirm
    from ledger import timings
    target = src/"target"
    initial = target/"w4-panel"
    panel = target/"w4-confirm"
    report = qa.report(panel)
    plan = read(panel/"plan.json")
    check(report["plan_valid"] is True and plan["runner"]==digest(profiling/"w4/paired.py")
          and plan["training"]==digest(profiling/"w3/tts.py"), "runner drift")
    device = read(initial/"Qs9s4h-A1/receipt.json")["device"]["uuid"]

    def one(path, label, fixed=False):
        row = read(path/("metrics.json" if fixed else "tts.json"))
        r,s,banks,audit,t = [read(path/(n+".json")) for n in
                             ("receipt","status","bank-digests","audit","timeline")]
        raw = (path/"input.json").read_bytes()
        check(s["ok"] is r["ok"] is True and r["device"]["uuid"]==device
              and row["input_sha256"]==r["inputSha256"]==s["inputSha256"]==sha256(raw).hexdigest()
              and row["algorithm"] == r["algorithm"] and r["gpu"]==r["schedule"]["curve"][-1]
              and row["train_s"]==r["gpu"]["train_s"] and row["stop"]==r["stopReason"]
              and row["rounds"]==r["gpu"]["rounds"] and row["solve_s"]==s["end_to_end_s"]
              and row["peak_MiB"]==s["localPeak"]/2**20 and row["peak_C"]==r["memory"]["peak_temp"]
              and t["graph"]["entries"]=={"new":[882,889056]}, "job binding")
        confirm(r,path/"residency.csv.gz")
        quality(audit,r["gpu"])
        policy(raw,banks,r,s,audit,row)
        curve = r["schedule"]["curve"]
        timeline(t,[c["rounds"] for c in curve],r)
        phases = timings(dict(status=s,receipt=r,audit=audit), t)
        check(phases==row["phases"],"phase mismatch")
        item = take(row, ("input_sha256","strategy","algorithm","kernel","launcher","worker",
                          "train_s","rounds","solve_s","half_pct","peak_C","peak_MiB","stop"))
        item.update(label=label, nodes=r["publicNodes"], build=r["buildSha256"],
                    phases=take(phases, PHASES), audit=take(audit,FIELDS),
                    curve=[take(c,(*FIELDS,"rounds","train_s")) for c in curve],
                    device_ms_per_round_median=median(1000*f[3]/f[1] for f in t["frames"]))
        if not fixed:
            item.update(take(row,("query_s","tts_s","passed","target_pct")))
            root = read(path/"root.json")
            qa.query_archive(path/"policy.rlp",raw,r,s,audit,root,qa.Game(json.loads(raw)),row)
            item["root_rows"]=len(root["page"]["rows"])
            timing(row,s,audit)
        if "reach" in row:
            check(read(path/"reach.json")==row["reach"],"reach identity")
            item["reach"]=take(row["reach"],("sha256","old_launches","launches","parent_rows",
                                             "edge_rows","descriptor_bytes"))
        return item

    original = qa.report(initial)
    before = original["boards"]["Qs9s4h"]["runs"]
    check(original["plan_valid"] and read(initial/"plan.json")==plan and
          [before[k]["status"] for k in qa.LABELS]==["passed","passed","passed","failed"],
          "unexpected interrupted panel")
    reject = read(initial/"Qs9s4h-A2/receipt.json")
    check(not reject["ok"] and "free memory guard" in reject["message"], "rejection")
    interrupted = [one(initial/f"Qs9s4h-{k}",k) for k in qa.LABELS[:3]]
    interrupted.append(dict(label="A2",failure="free memory guard",
                            spent_s=read(initial/"Qs9s4h-A2/status.json")["end_to_end_s"]))
    grouped = {}
    inputs = {}
    for board in qa.BOARDS:
        runs = report["boards"][board]["runs"]
        grouped[board]=[]
        for name in qa.LABELS:
            if runs[name]["status"] in ("passed","quality_miss"):
                grouped[board].append(one(panel/f"{board}-{name}",name))
            else:
                grouped[board].append(dict(label=name,status=runs[name]["status"]))
        inputs[board]=(json.dumps(qa.spec(board),indent=2)+"\n").encode()
    fixed = ([one(target/"w4-fixed"/name,name,True) for name in qa.LABELS]
             if (target/"w4-fixed/summary.json").exists() else [])
    p = read(target/"w4-proof.json")
    proof = take(p,("reference","candidate","source","arities"))
    proof["cases"]=[take(c,("width","parents","children","matched","digest")) for c in p["cases"]]
    check(proof["candidate"]==digest(target/"W4-GPU/propagate_w4.ptx")
          and proof["source"]==digest(src/"cuda/worker/kernels/propagate_w4.cu"), "candidate drift")
    pilots = {k:one(target/("w4-"+k),k) for k in ("quartic",*extras)
              if (target/("w4-"+k)/"tts.json").exists()}
    data = dict(format="riverline-w4/1",points=qa.POINTS,panel=grouped,fixed=fixed,
                differential=proof,pilots=pilots,interrupted=interrupted)
    data["root_review"]=inspect_root(src)
    out.mkdir(exist_ok=False,parents=True)
    for board,raw in inputs.items():
        (out/(board+".json")).write_bytes(raw)
    (out/"measurements.json").write_bytes((json.dumps(data,indent=2,allow_nan=False)+"\n").encode())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--extra",action="append",default=[],choices=("reach","reach-cubic"))
    args=parser.parse_args()
    export(args.source.resolve(),args.out,args.extra)
