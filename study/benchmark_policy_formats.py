"""Compare exact native/physical reader host timings and hypothetical probability rounding.
Run after study.benchmark_gpu_policy_frozen; no GPU solve, public fixtures only.
"""
from argparse import ArgumentParser
from pathlib import Path
import json, numpy as np
from time import perf_counter
from statistics import median
from study import policy_archive,policy_views
from study.test_gpu_frozen import packed_native
p=ArgumentParser()
p.add_argument("fixture_folder",type=Path)
root=p.parse_args().fixture_folder
records=[]
paths=[[],[0,0,"3c"],[0,0,"3c",0,0,"4d"]]
def ns(p):
 return [{"kind":"action","index":x} if type(x) is int else {"kind":"deal","card":x} for x in p]
for kind in ("shared","asymmetric"):
 folder=root/kind
 r=json.loads((folder/"policy.json").read_text())
 pp=folder/"policy-0.rls"
 nsr=r["frozenSource"]["artifactSha256"]; source=folder/"source.native"
 times={"physical":[],"native":[]}; metrics=[]
 for _ in range(3):
  for model in ("physical","native"):
   start=perf_counter()
   db=policy_archive.open_policy(pp,r["manifestSha256"]) if model=="physical" else packed_native.NativePolicy(source,nsr)
   opened=(perf_counter()-start)*1000
   try:
    t=[]
    for path in paths:
     tick=perf_counter()
     if model=="physical":
      x=db.policy_summary(path)
      x=db.policy_page(path,x["actor"] if x["actor"] is not None else 0)
     else:x=db.query(ns(path))
     t.append((perf_counter()-tick)*1000)
    tick=perf_counter()
    if model=="physical":
      x=db.policy_page(paths[-1],db.policy_summary(paths[-1])["actor"])
    else:x=db.query(ns(paths[-1]))
    t.append((perf_counter()-tick)*1000)
    times[model].append([opened,*t])
   finally:db.close()
 with policy_archive.open_policy(pp,r["manifestSha256"]) as db:
  c=policy_views.PolicyMetrics(db)
  for path in paths:
   tick=perf_counter();data,hit=c.read(path);metrics.append(dict(path=path,ms=(perf_counter()-tick)*1000,route=data.route,estimatedBytes=data.estimated_bytes))
  # Use a deterministic representative path sample plus every decision in two
  # small turn groups; quantize normalized probabilities, never raw E6M9.
  rows=[]
  for group in (0,1,8):
   start=0 if group==0 else db._tree.ntrunk
   nodes=db._tree.trunk if group==0 else db._tree.group
   for j,n in enumerate(nodes):
    if n.kind!="d":continue
    data=db._blocks.decision(group,start+j,n).reshape(len(n.edges),-1).T
    total=data.sum(axis=1,dtype=np.float64); keep=total>0
    data=data[keep].astype(np.float64)
    data/=data.sum(axis=1,keepdims=True)
    rows.extend(data)
  stats={}
  for enc in ("fp16","uint16-simplex"):
   err=[]; lost=0; support=0
   for p in rows:
    if enc=="fp16":
     q=p.astype(np.float16).astype(np.float64);q/=q.sum()
    else:
     v=p*65535;z=np.floor(v).astype(np.int64);z[np.argsort(-(v-z))[:65535-z.sum()]]+=1;q=z/65535
    err.extend(abs(p-q));lost+=int(np.sum((p>0)&(q==0)));support+=int(np.sum(p>0))
   stats[enc]=dict(maxAbsoluteProbabilityError=max(err),p99=float(np.percentile(err,99)),positiveSupportLost=lost,positiveSupport=support,rows=len(rows))
 records.append(dict(kind=kind,nodes=r["nodes"],policyBytes=pp.stat().st_size,nativeBytes=source.stat().st_size,
             readMediansMs={m:[median(col) for col in zip(*ts)] for m,ts in times.items()},metrics=metrics,quantizationStats=stats))
print(json.dumps(records,indent=2))
