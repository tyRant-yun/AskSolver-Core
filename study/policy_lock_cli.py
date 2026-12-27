"""Explicit host-only policy-lock preview/solve command; no automatic run."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
from . import policy_archive,policy_lock
from .policy_views import ResourceBudgetExceeded, HostSampleFailed
from .view import _decode
from .store import _check

MAX_REQUEST=128*1024

def worker_progress():
    """Only completed work checkpoints renew the host's inactivity watchdog."""
    last = perf_counter()
    sequence = 0
    def checkpoint():
        nonlocal last, sequence
        now = perf_counter()
        if now - last >= 1.:
            last = now
            sequence += 1
            print(f"lock-progress/1 {sequence}", file=sys.stderr, flush=True)
        # The host owns hard process cancellation. Local callers may supply
        # an actual cancellation predicate in place of this CLI checkpoint.
        return False
    return checkpoint


def run(args,q,cancel=None):
    _check(type(q) is dict and set(q)<= {"studyId","root","path","mode","rounds","rule","action","output"} and
           q.get("studyId")==args.digest and ("output" in q)==(q.get("action")=="solve"),"invalid policy lock request")
    reader=policy_lock.ReaderReservation(args.source_nodes,args.memory_bytes,cancel)
    with policy_archive.open_policy(args.archive,args.digest,admission=reader) as db:
        result=policy_lock.handle(db,q,memory_bytes=reader.remaining(db),output=q.get("output"),cancel=cancel)
        result["cost"]["estimatedReaderBytes"]=reader.bytes
        return result

def main(argv=None):
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("archive",type=Path);p.add_argument("digest")
    p.add_argument("--memory-bytes",type=int,required=True);p.add_argument("--source-nodes",type=int,required=True)
    args=p.parse_args(argv)
    try:
        raw=sys.stdin.buffer.read(MAX_REQUEST+1);_check(len(raw)<=MAX_REQUEST,"policy lock request too large")
        q=_decode(raw);result=run(args,q,worker_progress())
        print(json.dumps(dict(result=result),allow_nan=False))
    except ResourceBudgetExceeded as e:
        print(json.dumps(dict(error="RESOURCE_LIMIT",code="RESOURCE_LIMIT",limitDetail=e.detail)));return 1
    except (HostSampleFailed,MemoryError) as e:
        cause="host-sample" if isinstance(e,HostSampleFailed) else "allocation"
        print(json.dumps(dict(error=cause,code="RESOURCE_LIMIT")));return 1
    except (ValueError,TypeError,KeyError,IndexError,OSError,OverflowError) as e:
        message=str(e)
        code="LOCK_INVALID"
        print(json.dumps(dict(error=message[:300],code=code),allow_nan=False));return 1
    return 0

if __name__=="__main__":raise SystemExit(main())
