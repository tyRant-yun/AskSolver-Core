"""Bounded stdin/stdout adapter. Archive and budgets are controlled by the host."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

from study import policy_archive, policy_views, policy_lock
from study.view import _decode
from study.policy_lock_cli import worker_progress
from . import preview, run, wire
from .contract import MIB, require

MAX_REQUEST = 128 * 1024
MAX_RESULT = MIB


PAGE_PROTOCOL = "nearby-inspection/1"


def execute(args, q, cancel=None, *, pages=None):
    require(type(q) is dict and set(q) == {"action", "plan"} and type(q["plan"]) is dict and
            type(q["plan"]["rule"]) is dict and
            q["action"] in ("preview", "solve") and q["plan"]["studyId"] == args.digest,
            "invalid paired request")
    start = perf_counter()
    reader = policy_lock.ReaderReservation(args.source_nodes, args.memory_bytes, cancel)
    with policy_archive.open_policy(args.archive, args.digest, admission=reader) as db:
        opened = perf_counter()
        if q["plan"]["rule"]["kind"] == "opponent":
            from . import opponent, sensitivity
            action = opponent.preview if q["action"] == "preview" else sensitivity.run
        else:
            action = preview if q["action"] == "preview" else run
        extra = (dict(pages=pages) if pages is not None and q["action"]=="preview"
                 and q["plan"]["rule"]["kind"]=="opponent" else {})
        result = action(db, q["plan"], memory_bytes=reader.remaining(db), cancel=cancel, **extra)
        result["cost"]["estimatedReaderBytes"] = reader.bytes
        result["openMs"] = (opened-start)*1000
        result["workerMs"] = (perf_counter()-start)*1000
        return result


def pack(result, pages):
    envelope = wire.envelope(result)
    message = json.dumps(envelope, separators=(",", ":"), allow_nan=False)
    policy_lock.check_budget("report","bytes",len(message)+2,MAX_RESULT)
    if pages:
        # The primary message always has priority over optional read-ahead.
        # Cost includes the one authenticated reader shared by all pages.
        prefix = ',"nearby":['
        extras = []
        size = len(message)+len(prefix)+3
        for item in pages:
            item["result"].update(cost=result["cost"], buildMs=0., classifyMs=0., openMs=0., workerMs=0.)
            text = json.dumps(item, separators=(",", ":"), allow_nan=False)
            if size+len(text)+bool(extras) <= MAX_RESULT:
                size += len(text)+bool(extras)
                extras.append(text)
        if extras:
            message = message[:-1]+prefix+",".join(extras)+"]}"
    return message


def main(argv=None, *, read_ahead=False):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("archive", type=Path)
    parser.add_argument("digest")
    parser.add_argument("--memory-bytes", type=int, required=True)
    parser.add_argument("--source-nodes", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        raw = sys.stdin.buffer.read(MAX_REQUEST+1)
        require(len(raw) <= MAX_REQUEST, "oversized request")
        pages = [] if read_ahead else None
        result = execute(args, _decode(raw), worker_progress(), pages=pages)
        print(pack(result, pages))
        return 0
    except policy_views.ResourceBudgetExceeded as e:
        print(json.dumps(dict(error="RESOURCE_LIMIT", code="RESOURCE_LIMIT", limitDetail=e.detail)))
        return 1
    except (MemoryError, policy_views.HostSampleFailed) as e:
        cause = "host-sample" if isinstance(e,policy_views.HostSampleFailed) else "allocation"
        print(json.dumps(dict(error=cause,code="RESOURCE_LIMIT")))
        return 1
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, OSError) as e:
        import re
        # A caller sees bounded reason codes, never an archive path or traceback.
        reason = str(e) if isinstance(e, ValueError) and re.fullmatch(r"MODEL_[A-Z_]{1,32}",str(e)) else "LOCK_INVALID"
    print(json.dumps(dict(error=reason,code="LOCK_INVALID")))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
