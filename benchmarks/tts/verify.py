"""Recompute public summaries without a GPU, private ranges or original archives."""
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path
from statistics import median
import json
import sys

HERE = Path(__file__).resolve().parent
POINTS = [64,96,128,160,192,224,256,288,320,384,448,512,576,640,704,768]
PANEL = [(420,337),(1,2),(3,31),(32,33),(63,65),(256,257),(1023,1024),(1176,1176),
         (671,451),(671,672),(512,513),(1176,1176)]
W2 = "22e254b6b6ec01c920cec8ea11876a50f3e0c987a7f72aa857d7fa33f008a3a9"
W3 = "8f33040d46298163cc03d24827616e1426d45bae46744ea5d6400e00ed3120f6"
INPUT = "15c2931cb7fdecc143ad19c45ffe5f760b2caaa42e829fe8cccbf7fbff3c7835"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def quality(c):
    fields = ("bb_ev","sb_ev","bb_br","sb_br","half_pct")
    require(all(isfinite(c[k]) for k in fields), "nonfinite")
    require(abs(c["bb_ev"]+c["sb_ev"]) < 5e-4, "zero sum")
    result = (c["bb_br"]+c["sb_br"])*50/20
    require(result>=0 and abs(result-c["half_pct"]) < 1e-10, "half NashConv")
    return result


def inspect(job, name, target, gamma):
    require((job["name"],job["target_pct"],job["gamma"])==(name,target,gamma),"job")
    require(job["algorithm"] == f"alternating-dcfr-1.5-0-{gamma}-f32/1","algorithm")
    require(job["input_sha256"] == INPUT and job["nodes"]==1150908
            and job["kernel"]==W2 and job["root_rows"]==100,"identity")
    curve = job["curve"]
    points=sorted(POINTS+[464,480,496]) if name.startswith("refined") else POINTS
    require(curve and [c["rounds"] for c in curve]==points[:len(curve)],"checkpoints")
    elapsed=0
    for c in curve:
        require(elapsed < c["train_s"],"cumulative training")
        elapsed=c["train_s"]
        if quality(c)<=target:
            require(c is curve[-1], "late stop")
    last=curve[-1]
    hit=quality(last)<=target
    require(job["stop"]==("gpu-checkpoint-target" if hit else "iteration-limit")
            and (hit or last["rounds"]==POINTS[-1]),"stop")
    audit=job["audit"]
    q=quality(audit)
    require(abs(audit["bb_ev"]+audit["sb_ev"])<1e-7 and all(
        abs(last[k]-audit[k])<2e-4 for k in ("bb_ev","sb_ev","bb_br","sb_br")), "FP64")
    require(job["passed"] is (hit and q<=target),"false quality claim")
    solve,query,wall=job["solve_s"],job["query_s"],job["tts_s"]
    require(0<elapsed==job["train_s"]<=solve and query>0 and isfinite(wall)
            and 0<=wall-solve-query+1e-6<0.1, "clock")
    require(all(x>=0 for x in job["phases"].values())
            and isclose(sum(job["phases"].values()),solve),"phase sum")
    require(job["peak_C"]<83 and 0<job["peak_MiB"]<=10240,"guard")
    print(f'{name:10} {last["rounds"]:3} rounds  {q:.6f}%  {wall:.3f}s  '
          + ("quality met" if job["passed"] else "capped, no verified TTS"))


def verify(path):
    require(sha256((path/"input.json").read_bytes()).hexdigest()==INPUT,"input")
    data=json.loads((path/"measurements.json").read_bytes())
    require(data["format"]=="riverline-tts/1","version")
    specs=[("standard",.1,2),("explore",.5,2),("deep",.03,2),("gamma3",.1,3),
           ("refined3",.1,3),("refined2",.1,2)]
    for job,spec in zip(data["jobs"],specs,strict=True):
        inspect(job,*spec)
    for job in data["jobs"][:2]:
        for c,d in zip(job["curve"],data["jobs"][2]["curve"]):
            require(all(c[k]==d[k] for k in c if k!="train_s"),"different baseline curve")
    for job, original in zip(data["jobs"][4:], [data["jobs"][3],data["jobs"][0]], strict=True):
        by_round={c["rounds"]:c for c in original["curve"]}
        for c in job["curve"]:
            if c["rounds"] in by_round:
                require(all(c[k]==by_round[c["rounds"]][k] for k in c if k!="train_s"),"refined curve")
    proof=data["proof"]
    require(proof["measured"]==W3 and proof["w2"]==W2,"image")
    expected=[(w[i],w[1-i],i) for w in PANEL for i in (0,1)]
    keys=("hero","opponent","seat")
    for c,shape in zip(proof["cases"],expected,strict=True):
        require(tuple(c[k] for k in keys)==shape and c["rows"]==1176
                and c["matched_floats"]==1176*shape[0] and c["cpu_values"]>0,"incomplete panel")
    for c,i in zip(data["events"],[0,1,16,17,18,19,22,23],strict=True):
        require(all(c[k]==proof["cases"][i][k] for k in (*keys,"sha256")), "event output")
        label="W2" if i in (16,17) else "V01"
        require(c["reference"]==label and c["guarded_samples"]>0 and c["repetitions"]==64,"reference")
        g=c["abba_us"]
        require(len(g)==10 and all(isfinite(t) and t>0 for row in g for t in row),"events")
        a=median(t for x,_,_,y in g for t in (x,y))
        b=median(t for _,x,y,_ in g for t in (x,y))
        wins=sum(y+z<x+w for x,y,z,w in g)
        require(a==c["reference_us"] and b==c["candidate_us"] and wins==c["wins"],"medians")
        print(f'{c["hero"]}x{c["opponent"]} vs {label} {a:.2f} -> {b:.2f} us, '
              f'time change {100*(b/a-1):+.2f}%, {wins}/10 wins')
    print("Public summary checks passed")


if __name__=="__main__":
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"results")
