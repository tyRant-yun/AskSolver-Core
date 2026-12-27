"""Explicit bounded river strategy-only JSONL; no training in either reader."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
from . import reports, policy_views
from .policy_window import PolicyWindow,MetricPage,PROFILE
from .view import _MAX_LINE,_decode,_encode,_error,_send,_validate

STRATEGY=("meta","node","range","verify")
METRICS=("metric-range",)
EVALUATOR="explicit-river-window-fixed-policy/1"

def evaluator_sha():
    from . import policy_window,evaluate,cards,model
    paths=[Path(__file__),*(Path(m.__file__) for m in (policy_window,evaluate,cards,model,reports,policy_views))]
    return sha256(EVALUATOR.encode()+b"".join(sha256(path.read_bytes()).digest() for path in paths)).hexdigest()

def serve(db,mode,source,sink,*,budget=None):
    _send(sink,_encode(dict(ready=True,profile=PROFILE,mode=mode)))
    cache_key=cache=None
    while line:=source.readline(_MAX_LINE+1):
        try:
            if len(line)>_MAX_LINE:
                while line and not line.endswith(b"\n"):line=source.readline(_MAX_LINE+1)
                raise ValueError("request line too long")
            req=_decode(line);_validate(req,STRATEGY if mode=="strategy" else METRICS)
            op=req["op"];path=req.get("path",[]);seat=req.get("seat",0)
            db._unchanged()
            if op=="meta":out=db.meta
            elif op=="verify":out=dict(verified=db.verify())
            elif op=="node":out=reports.node(db,path)
            elif op=="range":out=reports.range_report(db,path,seat)
            else:
                key=db._key(path);hit=key==cache_key
                if not hit:cache=MetricPage(db,path,limit=budget);cache_key=key
                out=dict(reports.range_report(cache,path,seat),evaluation=dict(method=EVALUATOR,evaluatorSha256=evaluator_sha(),
                    archiveSha256=db.digest,cacheHit=hit,route="local"))
            db._unchanged()
            result=_encode(out)
        except Exception as e:
            result=_encode(policy_views.metric_failure(e) or _error(e))
        _send(sink,result)

def main(argv=None):
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument("archive");p.add_argument("digest");p.add_argument("mode",choices=("strategy","metrics"));p.add_argument("--budget-bytes",type=int);args=p.parse_args(argv)
    try:
        policy_views._workspace(args.budget_bytes)
        with PolicyWindow(args.archive,args.digest) as db:serve(db,args.mode,sys.stdin.buffer,sys.stdout.buffer,budget=args.budget_bytes)
    except Exception as e:
        _send(sys.stdout.buffer,_encode(_error(e)));return 1
    return 0

if __name__=="__main__":raise SystemExit(main())
