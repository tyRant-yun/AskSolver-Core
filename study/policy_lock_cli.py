"""Explicit host-only policy-lock preview/solve command; no automatic run."""
import argparse
import json
from pathlib import Path
import sys
from . import policy_archive,policy_lock
from .policy_views import _host_room
from .view import _decode
from .store import _check
from .capacity import MIB

MAX_REQUEST=128*1024

def run(args,q):
    _check(type(q) is dict and set(q)<= {"studyId","root","path","mode","rounds","rule","action","output"} and
           q.get("studyId")==args.digest and ("output" in q)==(q.get("action")=="solve"),"invalid policy lock request")
    # Conservative upper bound inherited from the bounded lock-window
    # producer. Public-node count is an overestimate for symmetry templates;
    # future Product integration must prove a tighter reader admission for
    # wide archives instead of bypassing this check.
    with args.archive.open("rb") as fp:
        size=fp.seek(0,2);_check(size>=56,"invalid reference size")
        fp.seek(-16,2);index=int.from_bytes(fp.read(8),"little");magic=fp.read(8)
    _check(magic==b"RLSTUDY3" and 0<index<=min(64*MIB,size-56) and
           0<args.source_nodes<=2**31,"invalid reference extent")
    room=min(args.memory_bytes,_host_room())
    reader=256*MIB+index*16+args.source_nodes*1024
    _check(0<room<=2<<30 and reader+MIB<room,"reference reader resource budget exceeded")
    with policy_archive.open_policy(args.archive,args.digest) as db:
        _check(db.meta["provenance"]["nodes"]==args.source_nodes,"reference node budget identity mismatch")
        result=policy_lock.handle(db,q,memory_bytes=room-reader,output=q.get("output"))
        result["cost"]["estimatedReaderBytes"]=reader
        return result

def main(argv=None):
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("archive",type=Path);p.add_argument("digest")
    p.add_argument("--memory-bytes",type=int,required=True);p.add_argument("--source-nodes",type=int,required=True)
    args=p.parse_args(argv)
    try:
        raw=sys.stdin.buffer.read(MAX_REQUEST+1);_check(len(raw)<=MAX_REQUEST,"policy lock request too large")
        q=_decode(raw);result=run(args,q)
        print(json.dumps(dict(result=result),allow_nan=False))
    except (ValueError,TypeError,KeyError,IndexError,MemoryError,OSError) as e:
        message=str(e)
        code="RESOURCE_LIMIT" if isinstance(e,MemoryError) or "budget" in message else "LOCK_INVALID"
        print(json.dumps(dict(error=message[:300],code=code),allow_nan=False));return 1
    return 0

if __name__=="__main__":raise SystemExit(main())
