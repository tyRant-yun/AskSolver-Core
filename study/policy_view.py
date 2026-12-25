"""Explicit research CLI for policy-lossless-1; existing Study CLI unchanged.

Read-only, two separate JSONL processes so a slow fixed-policy value request
cannot block strategy navigation. Trusted host supplies archive and manifest.
"""
import argparse
import sys

from .policy_archive import open_policy
from .policy_views import PolicyMetrics, strategy_query, metric_query, archive_stamp, MAX_WORK_BYTES
from .view import _MAX_LINE, _decode, _encode, _error, _send, _validate

_STRATEGY = ("meta", "node", "range", "chance", "chance-menu", "verify")
_METRICS = ("metric-range",)


def serve(db, mode, source, sink, budget=MAX_WORK_BYTES):
    stamp = archive_stamp(db)
    metrics = None
    _send(sink, _encode({"ready": True, "profile": "fixed-policy-lazy/1", "mode": mode}))
    while line := source.readline(_MAX_LINE + 1):
        try:
            if len(line) > _MAX_LINE:
                while line and not line.endswith(b"\n"):
                    line = source.readline(_MAX_LINE + 1)
                raise ValueError("request line too long")
            req = _decode(line)
            _validate(req, _STRATEGY if mode == "strategy" else _METRICS)
            if archive_stamp(db) != stamp:
                raise ValueError("policy archive changed")
            op, path, seat = req["op"], req.get("path", []), req.get("seat", 0)
            if op == "meta":
                out = dict(db.meta, readerProtocol="chance-menu/1")
                # A policy-only reader never provides stored-value capabilities.
                out.pop("valueReaderProtocol", None)
            elif op == "verify":
                out = {"verified": db.verify()}
            elif op == "metric-range":
                if metrics is None:
                    metrics = PolicyMetrics(db,limit=budget)
                out = metric_query(db, metrics, path, seat)
            else:
                out = strategy_query(db, op, path, seat)
            if archive_stamp(db) != stamp:
                raise ValueError("policy archive changed")
            result = _encode(out)
        except Exception as e:
            result = _encode(_error(e))
        _send(sink, result)


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("archive")
    parser.add_argument("digest")
    parser.add_argument("mode", choices=("strategy", "metrics"))
    parser.add_argument("--budget-bytes",type=int,default=MAX_WORK_BYTES)
    args = parser.parse_args(argv)
    if not 0<args.budget_bytes<=MAX_WORK_BYTES:
        parser.error("invalid fixed-policy memory budget")
    try:
        with open_policy(args.archive, args.digest) as db:
            serve(db, args.mode, sys.stdin.buffer, sys.stdout.buffer, args.budget_bytes)
    except BrokenPipeError:
        return 1
    except Exception as e:
        _send(sys.stdout.buffer, _encode(_error(e)))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
