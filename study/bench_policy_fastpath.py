"""Paired CPU-only frozen-policy save/open benchmark; no solver or user inputs.

Run this file in two clean checkouts via PYTHONPATH, with --generate exactly
once and --case repeatedly against the identical public frozen source. Default
widths 128/192, hard cap 256/384; expected FP32 logical bytes below 100 MiB.
"""
from hashlib import sha256, file_digest
from itertools import chain, combinations
from pathlib import Path
from random import Random
from time import perf_counter, process_time
import json
import os
import sys

import numpy as np
from cuda.worker.game import DECK
from study import compact, frozen_policy, policy_archive
from study.bench_policy_archive_pipeline import peak_rss
from study.frozen_source import make_frozen_receipt
from study.test_compact import FRAME

MIB = 1<<20
def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()

def generate(folder, widths):
    if max(widths)>384 or sum(widths)>640 or min(widths)<2:
        raise ValueError("public benchmark width cap")
    folder.mkdir(parents=True,exist_ok=False)
    lines=FRAME.decode().splitlines()
    combos=list(combinations((c for c in DECK if c not in ("Jh","9d","2d")),2))
    rng=Random(1225)
    lines[5]=",".join("".join(h)+":1" for h in rng.sample(combos,widths[0]))
    lines[6]=",".join("".join(h)+":1" for h in rng.sample(combos,widths[1]))
    frame=("\n".join(lines)+"\n").encode()
    (folder/"frame.txt").write_bytes(frame)
    game,tree=compact.geometry(frame)
    slots=tree.turn_cells+tree.river_cells
    if 4*slots>100*MIB:raise ValueError("public benchmark source exceeds 100MiB logical policy")
    witness=folder/"topology.tsv"
    with witness.open("wb") as fp:
        for n in chain(tree.trunk,tree.group):
            f=(["d",n.seat,n.amount,*(k for k,_ in n.edges)] if n.kind=="d" else
               ["f",n.seat,int(2*n.amount)] if n.kind=="f" else ["c",n.amount] if n.kind=="c" else ["s",int(2*n.amount)])
            fp.write((" ".join(map(str,f))+"\n").encode("ascii"))
    r=np.random.default_rng(734)
    with (folder/frozen_policy.DATA).open("wb") as fp:
        for at in range(0,slots,1<<18):
            # Full native u16 entropy, exact zeros, and low positive codes.
            a=r.integers(0,65536,min(1<<18,slots-at),dtype=np.uint16).astype("<u2",copy=False)
            a[::3]=0
            a[1::71]=1
            fp.write(memoryview(a).cast("B"))
    desc=dict(format=frozen_policy.FORMAT,dtype="u16le",bits=16,slots=slots,bytes=2*slots,
              order="physical-average/2",forcedCode=1,normalization="positive-sum-uniform-zero/1")
    (folder/frozen_policy.DESCRIPTOR).write_text(json.dumps(desc,sort_keys=True,separators=(",",":")))
    capture_start=perf_counter()
    with frozen_policy.PackedPhysicalPolicy(folder,slots,16) as r:
        pins=r.capture()
    captured=perf_counter()-capture_start
    # Synthetic source identity only; not learned EV, not a convergence result.
    provenance=dict(sourceCommit="a"*40,candidateSha256="b"*64,evCbb=[0.,0.],brCbb=[1.,1.],
        trainingEvCbb=[0.,0.],trainingBrCbb=[1.,1.],halfCbb=1.,rounds=100,stop="rounds",
        targetCbb=0.,targetMet=False,solverTargetMet=False,auditRequested=False,scoreSource="training",
        bits=16,policySourceEncoding=frozen_policy.FORMAT,**pins)
    quality={k:provenance[k] for k in ("evCbb","brCbb","trainingEvCbb","trainingBrCbb","halfCbb","rounds","stop",
                                  "targetCbb","targetMet","solverTargetMet","auditRequested","scoreSource")}
    topo=compact.witness(tree,witness);inputsha=sha256(frame).hexdigest()
    meta=compact.metadata(game,tree,dict(provenance,inputSha256=inputsha,topologySha256=topo))
    sealed=make_frozen_receipt(backend="cpu",encoding=frozen_policy.FORMAT,input_sha256=inputsha,
        topology_sha256=topo,game_id=meta["gameId"],source_commit=provenance["sourceCommit"],
        build_sha256=provenance["candidateSha256"],algorithm="compact-dcfr/2",rounds=100,
        public_nodes=tree.nodes,scope="complete-tree",quality_basis="training-source",source_quality=quality,
        artifact_sha256=pins["nativePolicySha256"],artifact_bytes=2*slots,logical_policy_bytes=4*slots,
        policy_sha256=pins["policySha256"],mapping_sha256=pins["nativePolicyDescriptorSha256"],precision={"bits":16})
    (folder/"witness.json").write_text(json.dumps(dict(provenance=provenance,receipt=sealed)))
    return dict(synthetic=True,widths=widths,nodes=tree.nodes,packedBytes=2*slots,logicalBytes=4*slots,
                sourceCaptureSeconds=captured,policySha256=pins["policySha256"])

def memory():
    result=peak_rss()
    if sys.platform.startswith("linux"):
        # Samples are not a measured private peak.
        fields={}
        with open("/proc/self/smaps_rollup","r",encoding="ascii") as fp:
            for row in fp:
                if row.startswith(("Private_Clean:","Private_Dirty:")):
                    fields[row.split(":")[0]]=int(row.split()[1])*1024
        result["sampledPrivateBytes"]=sum(fields.values())
    return result

def case(folder,name):
    frame=(folder/"frame.txt").read_bytes()
    w=json.loads((folder/"witness.json").read_text());dest=folder/(name+".rls")
    timings={}
    m0=memory()
    def validate(path,pin):
        tick=perf_counter()
        with policy_archive.open_policy(path,pin) as db:
            timings["prePublishOpenSeconds"]=perf_counter()-tick
            tick=perf_counter()
            assert db.summary([])["ev"]==[None,None]
            for s in (0,1):
                assert db.page([],s)["metricsState"]=="not-materialized"
            timings["prePublishRootReadSeconds"]=perf_counter()-tick
    wall,cpu=perf_counter(),process_time()
    result=policy_archive.save_policy(frame,folder,dest,w["provenance"],frozen_source=w["receipt"],workers=2,validate=validate)
    timings["saveWallSeconds"]=perf_counter()-wall
    timings["saveCpuSeconds"]=process_time()-cpu
    m1=memory()
    tick=perf_counter()
    with policy_archive.open_policy(dest,result["manifestSha256"]) as db:
        timings["freshOpenSeconds"]=perf_counter()-tick
        m2=memory()
        tick=perf_counter()
        root=db.page([],0)
        timings["firstRootPageSeconds"]=perf_counter()-tick
        tick=perf_counter()
        river=db.page([0,0,"Ac",0,0,"8c"],0)
        timings["firstRiverPageSeconds"]=perf_counter()-tick
        m3=memory()
        tick=perf_counter()
        assert db.verify(workers=2)
        timings["independentVerifySeconds"]=perf_counter()-tick
        layouts=dict(builds=getattr(db._blocks,"layout_builds",None),
                     peakReservedBytes=getattr(db._blocks,"layout_cache_peak_bytes",None))
        m4=memory()
    archive_sha=digest(dest); archive_bytes=dest.stat().st_size
    dest.unlink()
    return dict(name=name,sourcePolicySha256=result["provenance"]["policySha256"],
                archiveSha256=archive_sha,manifestSha256=result["manifestSha256"],archiveBytes=archive_bytes,
                pageSha=sha256(json.dumps([root,river],sort_keys=True).encode()).hexdigest(),
                timings=timings,saveTimings=result["saveTimings"],native=result["nativeFreezeRead"],
                layoutCache=layouts,memory=dict(initial=m0,afterSave=m1,afterOpen=m2,firstRiver=m3,afterVerify=m4))

if __name__=="__main__":
    path=Path(sys.argv[2]).resolve()
    if sys.argv[1]=="--generate":
        report=generate(path,tuple(map(int,sys.argv[3:5])) if len(sys.argv)>3 else (128,192))
    elif sys.argv[1]=="--case":report=case(path,sys.argv[3])
    else:raise ValueError("use --generate or --case")
    print(json.dumps(report,allow_nan=False))
