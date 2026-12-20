"""Short public, fixed-work DCFR A/B. Four independent archives per batch."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from check_showdown import WORKER, kernel_images, public_spot, profile, check, TILE_SHA256, synthetic, spots, Game, build_input, B
from cases import G
from menus import read, write, digest
from protocol import schedule
import runner


def verified(path):
    data = read(path)
    code = sha256(kernel_images(WORKER/"kernels")).hexdigest()
    check(data["measured"] == code and data["reference"] == TILE_SHA256 and
          data["source"] == "synthetic" and len(data["cases"]) == 16, "wrong comparison")
    expected = []
    for cfg in spots(None):
        widths = Game(build_input(cfg, profile(B, B))).widths
        expected.extend((s, widths[s], widths[1-s]) for s in (0, 1))
    check([(c["seat"], c["hero"], c["opponent"]) for c in data["cases"]] == expected
          and data["reference_entries"] == ["parallel", "gather"]
          and data["measured_entries"] == ["showdown"], "wrong differential panel")
    for case in data["cases"]:
        check(case["rows"]==1176 and case["matched_floats"]==1176*case["hero"]
              and case["cpu_values"]>0, "incomplete differential")
    return code


def snapshot():
    return subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu,memory.free,power.draw,temperature.gpu",
        "--format=csv,noheader,nounits","-i","0"],text=True).strip()


def main(out, proof, rounds, wide, second=False):
    runner.env()
    from seal import record
    from evaluate import resident
    os.environ["V01_SHA"] = verified(proof)
    runner.WORKER = HERE
    spot, config = public_spot(),profile(*G)
    if second:
        check(wide, "second board requires synthetic wide ranges")
        spot = dict(spot, board=["Qs", "9s", "4h"])
    if wide:
        spot = synthetic(spot, 671, 451)
    plan = schedule(rounds, [rounds//2])
    out.mkdir(parents=True,exist_ok=False)
    write(out/"plan.json", dict(rounds=rounds, order="ABBA", wide=wide, board=spot["board"], profile=config,
        tile=TILE_SHA256, showdown=os.environ["V01_SHA"], proof=digest(proof),
        harness={f.name:digest(f) for f in HERE.glob("*.py")}))
    prior = None
    stats = []
    for name in ("A1","B1","B2","A2"):
        backend = "tile" if name[0]=="A" else "showdown"
        os.environ["V01_BACKEND"] = backend
        folder = out/name
        check(shutil.disk_usage(out).free > 6<<30, "disk reserve")
        before = snapshot()
        print(name,backend,"pre-load gpu%,freeMiB,W,C",before,flush=True)
        audit,_,s = runner.solve(folder,spot,config,plan,exploratory=True,workers=4,
                                 timeout=180,cancel=out/"STOP")
        r=read(folder/"receipt.json")
        resident(r)
        runner.validate(folder,spot,config,plan,exploratory=True)
        sig = record(folder)
        t = read(folder/"timeline.json")
        key = [next(iter(t["graph"]["entries"].values())), s["inputSha256"],s["nodes"],s["iterations"],s["stop"],r["fp32TableBytes"],
               r["device"]["uuid"],r["algorithm"],sig["banks"],
               [[c[k] for k in ("rounds","bb_ev","sb_ev","bb_br","sb_br","half_pct")]
                for c in r["schedule"]["curve"]],
               [audit[k] for k in ("bb_ev","sb_ev","bb_br","sb_br","half_pct")]]
        if prior is None:
            prior = key
        check(key==prior and s["iterations"]==rounds and s["stop"]=="iteration-limit",
              "policy, checkpoint, device or game changed")
        row=dict(name=name,backend=backend,pre=before,post=snapshot(),nodes=s["nodes"],
                 train_s=r["gpu"]["train_s"],worker_s=s["worker_s"],e2e_s=s["end_to_end_s"],
                 stream_s=sum(f[3] for f in t["frames"]), kernels=t["graph"]["nodes_per_round"],
                 entries=t["graph"]["entries"],
                 audit_s=audit["audit_s"],strategy=sig["strategySha256"],half_pct=audit["half_pct"],
                 peak_C=r["memory"]["peak_temp"],peak_MiB=s["localPeak"]/2**20,
                 gpu_max_delta=audit["gpu_max_delta"],build=r["buildSha256"])
        print(name, "train, e2e, graph nodes",row["train_s"],row["e2e_s"],row["kernels"],flush=True)
        write(folder/"metrics.json",row)
        stats.append(row)
    a,b,c,d = stats
    check(a["build"]==d["build"]!=b["build"]==c["build"] and
          a["kernels"]==d["kernels"]>b["kernels"]==c["kernels"],"backend mismatch")
    write(out/"summary.json",stats)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--proof",type=Path,required=True)
    p.add_argument("--rounds",type=int,choices=[16,32,64],default=32)
    p.add_argument("--wide", action="store_true", help="synthetic 671 x 451 ranges")
    p.add_argument("--second", action="store_true", help="use Qs9s4h for the wide test")
    a=p.parse_args()
    main(a.out,a.proof,a.rounds,a.wide,a.second)
