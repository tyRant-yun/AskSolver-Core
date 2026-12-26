"""Reproduce host-only save comparisons with a fixed synthetic native freeze."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter

from . import gpu_frozen, gpu_policy_frozen
from .test_gpu_frozen import fixture

def main():
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path,help="Fresh output directory; synthetic fixtures only")
    p.add_argument("--repeats",type=int,choices=(1,3),default=3)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    commit=subprocess.check_output(["git","rev-parse","HEAD"]).decode().strip()
    report=[]
    for shared in (True,False):
        folder=a.output/("shared" if shared else "asymmetric");folder.mkdir()
        started=perf_counter();src,receipt,_,_,tree,_,_=fixture(folder,shared)
        freeze_seconds=perf_counter()-started
        records=dict(policy=[],standard=[],compact=[],full=[])
        for i in range(a.repeats):
            order=("policy","standard","compact","full")
            for mode in order[i:]+order[:i]:
                output=folder/f"{mode}-{i}.rls"
                started=perf_counter()
                if mode=="policy":
                    result=gpu_policy_frozen.save_native_policy(src,receipt["manifestSha256"],output,
                            source_commit=commit,expected=receipt,workers=2)
                else:
                    result=gpu_frozen.save_native_s3(src,receipt["manifestSha256"],output,
                            mode=mode,source_commit=commit,expected=receipt)
                t=perf_counter()-started
                records[mode].append(dict(seconds=t,archiveBytes=output.stat().st_size,
                                          resultSeconds=result.get("seconds"),valueReady=mode!="policy"))
                if i==0:
                    (folder/f"{mode}.json").write_text(json.dumps(result,sort_keys=True,indent=2))
                else:
                    output.unlink()
        report.append(dict(shared=shared,publicNodes=tree.nodes,nativeBytes=src.stat().st_size,
            frozenPolicyBytes=tree.state//2,hostFixtureFreezeSeconds=freeze_seconds,repeats=records,
            median={k:dict(seconds=median(x["seconds"] for x in v),archiveBytes=v[0]["archiveBytes"]) for k,v in records.items()}))
    (a.output/"bench.json").write_text(json.dumps(report,sort_keys=True,indent=2))
    print(json.dumps(report,sort_keys=True))

if __name__=="__main__":
    main()
