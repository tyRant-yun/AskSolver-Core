"""Explicit research CLI for policy-lossless-1; existing Study CLI unchanged.

Read-only separate JSONL modes: strategy, fixed-policy metrics, reached
equity. Slow value requests must not block navigation or independent equity.
Trusted host supplies archive and manifest; the new mode is opt-in.
"""
import argparse
import sys

from .policy_archive import open_policy
from .policy_views import PolicyMetrics, strategy_query, metric_query, archive_stamp, MAX_WIRE_BYTES, metric_failure
from .policy_equity import PolicyEquity, equity_query
from .view import _MAX_LINE, _decode, _encode, _error, _send, _validate

_STRATEGY = ("meta", "node", "range", "chance", "chance-menu", "verify")
_METRICS = ("metric-range",)
_EQUITY = ("equity-range",)


def serve(db, mode, source, sink, budget=None):
    if mode=="hybrid":
        from .policy_hybrid import serve_hybrid
        return serve_hybrid(db,source,sink,budget)
    stamp = archive_stamp(db)
    metrics = None
    equity = None
    operations={"strategy":_STRATEGY,"metrics":_METRICS,"equity":_EQUITY}[mode]
    _send(sink, _encode({"ready": True, "profile": "fixed-policy-lazy/1", "mode": mode}))
    while line := source.readline(_MAX_LINE + 1):
        try:
            if len(line) > _MAX_LINE:
                while line and not line.endswith(b"\n"):
                    line = source.readline(_MAX_LINE + 1)
                raise ValueError("request line too long")
            req = _decode(line)
            _validate(req, operations)
            if archive_stamp(db) != stamp:
                raise ValueError("policy archive changed")
            op, path, seat = req["op"], req.get("path", []), req.get("seat", 0)
            if op == "meta":
                out = dict(db.meta, readerProtocol="chance-menu/1",
                           policyAttributionProtocol="fixed-policy-attribution/1")
                # A policy-only reader never provides stored-value capabilities.
                out.pop("valueReaderProtocol", None)
            elif op == "verify":
                out = {"verified": db.verify()}
            elif op == "metric-range":
                if metrics is None:
                    metrics = PolicyMetrics(db,limit=budget)
                out = metric_query(db, metrics, path, seat)
            elif op == "equity-range":
                if equity is None:
                    equity=PolicyEquity(db,limit=budget)
                out=equity_query(db,equity,path,seat)
            else:
                out = strategy_query(db, op, path, seat)
            if archive_stamp(db) != stamp:
                raise ValueError("policy archive changed")
            result = _encode(out)
        except Exception as e:
            result = _encode(metric_failure(e) or _error(e))
        _send(sink, result)


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("archive")
    parser.add_argument("digest")
    parser.add_argument("mode", choices=("strategy", "metrics", "equity", "hybrid"))
    parser.add_argument("--budget-bytes",type=int,help="Explicit workspace cap in bytes, defaults to host admission")
    args = parser.parse_args(argv)
    if args.budget_bytes is not None and not 0<args.budget_bytes<=MAX_WIRE_BYTES:
        parser.error("invalid fixed-policy memory budget")
    try:
        with open_policy(args.archive, args.digest) as db:
            serve(db, args.mode, sys.stdin.buffer, sys.stdout.buffer, args.budget_bytes)
    except BrokenPipeError:
        return 1
    except Exception as e:
        _send(sys.stdout.buffer, _encode(metric_failure(e) or _error(e)))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
