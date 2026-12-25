"""Read-only JSON CLI and newline-delimited query service for Study archives."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
import sys

from study import reports
from study.store import open_study as Study


_OPS = ("meta", "node", "hand", "range", "page", "chance", "chance-menu", "compare", "verify", "inspect",
        "evaluate", "contributions", "blockers", "strategy-node", "strategy-range")
_CLI_OPS = (*_OPS, "serve", "aggregate")
_FIELDS = {"op", "path", "seat", "start", "combo"}
_CARDS = {rank + suit for rank in "23456789TJQKA" for suit in "cdhs"}
# Includes the line ending, when present.
_MAX_LINE = 16 * 1024


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _finite_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON number")
    return value


def _decode(data):
    try:
        if isinstance(data, bytes):
            data = data.decode("utf-8")
        return json.loads(data, object_pairs_hook=_unique_object,
                          parse_float=_finite_float, parse_constant=_finite_float)
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise ValueError("invalid UTF-8 JSON") from None


def _validate(request, operations=_OPS):
    if not isinstance(request, dict) or request.keys() - _FIELDS:
        raise ValueError("invalid request fields")
    op = request.get("op")
    if op not in operations:
        raise ValueError("unknown operation")
    path = request.get("path", [])
    if not isinstance(path, list) or not all(
        (type(step) is int and step >= 0) or
        (isinstance(step, str) and step in _CARDS)
        for step in path
    ):
        raise ValueError("invalid path")
    seat = request.get("seat", 0)
    if type(seat) is not int or seat not in (0, 1):
        raise ValueError("invalid seat")
    start = request.get("start", 0)
    if type(start) is not int or start < 0:
        raise ValueError("invalid start")
    combo = request.get("combo")
    if op in ("hand", "contributions", "blockers") or "combo" in request:
        if (not isinstance(combo, str) or combo[:2] not in _CARDS
                or combo[2:] not in _CARDS or combo[:2] == combo[2:]):
            raise ValueError("invalid combo")


def _query(db, other, *, op, path=None, seat=0, start=0, combo=None):
    path = [] if path is None else path
    if op in ("strategy-node", "strategy-range"):
        from study.stream_reader import strategy_query
        return strategy_query(db, op, path, seat)
    if op == "evaluate":
        if not hasattr(getattr(db, "_blocks", None), "geometry"):
            raise ValueError("evaluation requires physical S3")
        from study.decoded import quality
        return quality(db)
    if op in ("contributions", "blockers"):
        from study.analysis import contributions, blockers
        return blockers(db, path, combo) if op == "blockers" else contributions(db, path, seat, combo)
    if op == "meta":
        return db.meta
    if op == "node":
        return reports.node(db, path)
    if op == "hand":
        return reports.hand(db, path, seat, combo)
    if op == "range":
        return reports.range_report(db, path, seat)
    if op == "page":
        return db.page(path, seat, start)
    if op == "inspect":
        from study.inspection import inspect
        return inspect(db, path, seat, start)
    if op == "chance-menu":
        return reports.chance_menu(db, path)
    if op == "chance":
        return reports.chance(db, path)
    if op == "compare":
        if other is None:
            raise ValueError("compare requires --other ARCHIVE DIGEST")
        return reports.compare(db, other, path)
    return {"verified": db.verify()}


def _error(exc):
    if isinstance(exc, OSError):
        return {"error": "archive or stream I/O failed"}
    if isinstance(exc, LookupError):
        return {"error": "path or hand not found"}
    if isinstance(exc, UnicodeError):
        return {"error": "invalid UTF-8 JSON"}
    if isinstance(exc, ValueError):
        return {"error": (str(exc) or "invalid value")[:240]}
    return {"error": "query failed"}


def _encode(result):
    return (json.dumps(result, ensure_ascii=False, allow_nan=False,
                       separators=(",", ":")) + "\n").encode("utf-8")


def _send(sink, result):
    sink.write(result)
    sink.flush()


def _serve(db, other, source, sink):
    _send(sink, _encode({"ready": True}))
    while line := source.readline(_MAX_LINE + 1):
        if len(line) > _MAX_LINE:
            # Discard the rest of the physical line with bounded reads.
            while line and not line.endswith(b"\n"):
                line = source.readline(_MAX_LINE + 1)
            result = _encode({"error": "request line too long"})
        else:
            try:
                request = _decode(line)
                _validate(request)
                out = _query(db, other, **request)
                # Additive reader capabilities; never change archive metadata.
                if request["op"] == "meta":
                    from study.stream_reader import STORED_VALUE_PROTOCOL, supports_stored_strategy
                    out = dict(out, readerProtocol="chance-menu/1")
                    out.pop("valueReaderProtocol", None)
                    if supports_stored_strategy(db):
                        out["valueReaderProtocol"] = STORED_VALUE_PROTOCOL
                result = _encode(out)
            except Exception as exc:
                result = _encode(_error(exc))
        _send(sink, result)


def _samples(db, path, weight, additional):
    yield db, path, weight
    for filename, digest, raw_path, raw_weight in additional:
        sample_path = _decode(raw_path)
        _validate({"op": "node", "path": sample_path})
        with Study(filename, digest) as sample:
            yield sample, sample_path, _finite_float(raw_weight)


def main(argv=None):
    """Command entry point for both python -m and a zipapp."""
    parser = _Parser(allow_abbrev=False, description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("digest")
    parser.add_argument("op", choices=_CLI_OPS)
    parser.add_argument("--path", default="[]")
    parser.add_argument("--seat", type=int, default=0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--combo")
    parser.add_argument("--other", nargs=2, metavar=("ARCHIVE", "DIGEST"))
    parser.add_argument("--weight", type=float, help="external sample weight of the first archive")
    parser.add_argument("--sample", action="append", nargs=4, default=[],
                        metavar=("ARCHIVE", "DIGEST", "PATH", "WEIGHT"))

    sink = sys.stdout.buffer
    try:
        args = parser.parse_args(argv)
        request = {"op": args.op, "path": _decode(args.path),
                   "seat": args.seat, "start": args.start}
        if args.combo is not None:
            request["combo"] = args.combo
        _validate(request, _CLI_OPS)
        if args.op != "aggregate" and (args.sample or args.weight is not None):
            raise ValueError("sample weights apply only to aggregate")
        with ExitStack() as stack:
            db = stack.enter_context(Study(args.archive, args.digest))
            other = stack.enter_context(Study(*args.other)) if args.other else None
            if args.op == "serve":
                _serve(db, other, sys.stdin.buffer, sink)
            elif args.op == "aggregate":
                weight = 1.0 if args.weight is None else args.weight
                samples = _samples(db, request["path"], weight, args.sample)
                _send(sink, _encode(reports.aggregate(samples)))
            else:
                _send(sink, _encode(_query(db, other, **request)))
    except BrokenPipeError:
        return 1
    except Exception as exc:
        try:
            _send(sink, _encode(_error(exc)))
        except (OSError, ValueError):
            return 1
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
