"""Bounded stdin/stdout adapter. Archive and budgets are controlled by the host."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

from study import policy_archive, policy_views
from study.view import _decode
from . import preview, run
from .contract import MIB, require

MAX_REQUEST = 128 * 1024
MAX_RESULT = MIB


def execute(args, q):
    require(type(q) is dict and set(q) == {"action", "plan"} and
            q["action"] in ("preview", "solve") and q["plan"]["studyId"] == args.digest,
            "invalid paired request")
    with args.archive.open("rb") as fp:
        size = fp.seek(0, 2)
        require(size >= 56, "invalid reference size")
        fp.seek(-16, 2)
        index = int.from_bytes(fp.read(8), "little")
        require(fp.read(8) == b"RLSTUDY3" and 0 < index <= min(64*MIB, size-56) and
                0 < args.source_nodes <= 2**31, "invalid reference extent")
    # Preserve Study's current conservative allowance even for narrow subtrees.
    room = min(args.memory_bytes, policy_views._host_room())
    reader = 256*MIB + index*16 + args.source_nodes*1024
    if not reader + MIB < room <= 2 << 30:
        raise policy_views.ResourceBudgetExceeded("source reader budget exceeded")
    start = perf_counter()
    with policy_archive.open_policy(args.archive, args.digest) as db:
        require(db.meta["provenance"]["nodes"] == args.source_nodes, "source cost mismatch")
        opened = perf_counter()
        action = preview if q["action"] == "preview" else run
        result = action(db, q["plan"], memory_bytes=room-reader)
        result["cost"]["estimatedReaderBytes"] = reader
        result["openMs"] = (opened-start)*1000
        result["workerMs"] = (perf_counter()-start)*1000
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("archive", type=Path)
    parser.add_argument("digest")
    parser.add_argument("--memory-bytes", type=int, required=True)
    parser.add_argument("--source-nodes", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        raw = sys.stdin.buffer.read(MAX_REQUEST+1)
        require(len(raw) <= MAX_REQUEST, "oversized request")
        result = execute(args, _decode(raw))
        message = json.dumps(dict(result=result), separators=(",", ":"), allow_nan=False)
        if len(message) > MAX_RESULT:
            raise policy_views.ResourceBudgetExceeded("report budget exceeded")
        print(message)
        return 0
    except (MemoryError, policy_views.ResourceBudgetExceeded):
        code = "RESOURCE_LIMIT"
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, OSError):
        code = "LOCK_INVALID"
    print(json.dumps(dict(error=code, code=code)))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
