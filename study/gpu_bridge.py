"""Compile relative Study rules into GPU lock requests against one frozen RLP."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from . import locks
from .build import _json
from .reports import _rows
from .store import Study, _path, open_study


def _reference(db):
    meta = db.meta
    source = meta.get("provenance")
    if not isinstance(source, dict):
        raise ValueError("missing RLP provenance")
    if "cpu" in source:
        raise ValueError("GPU locks require an original RLP reference")
    for key in ("inputSha256", "manifestSha256"):
        digest = source.get(key)
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"expected RLP {key}")
    prefix = source.get("prefix")
    if not isinstance(prefix, list):
        raise ValueError("missing RLP prefix")
    _path(prefix)
    if (meta.get("mode") != "fixed-policy" or source.get("algorithm") == "uniform"
            or meta.get("rules") or meta.get("constraints")):
        raise ValueError("expected an unmodified RLP policy")
    if isinstance(db, Study):
        # The RLP provenance survives S1 training and constrained re-solves.
        # Only the Study's own rounds must be zero, not the source GPU rounds.
        if (meta.get("referenceRounds") != 0 or meta.get("rounds") != 0
                or meta.get("quality") != {}):
            raise ValueError("expected a fixed-policy RLP import")
    elif prefix:
        raise ValueError("a full-tree Study must start at the flop")
    return source


def _report(db, path, source):
    absolute = source["prefix"] + path
    if len(absolute) > 24:
        raise ValueError("worker paths are limited to 24 steps")
    summary = db.summary(path)
    if summary["path"] != path or summary["kind"] != "decision":
        raise ValueError("expected a decision at the requested path")
    if summary.get("gameId") != db.meta.get("gameId"):
        raise ValueError("wrong reference game")
    if (summary["board"][:3] != source.get("sourceBoard")
            or summary["board"][3:] != [step for step in absolute if isinstance(step, str)]):
        raise ValueError("path deals disagree with the reference board")
    # Preserve every original field, including zero-mass and blocked hands.
    # Rebase before hashing. Page metadata and display-only fields stay out.
    return dict(summary, path=absolute, rows=[list(_rows(db, path, s)) for s in (0, 1)])


def _request(report, rule):
    match rule:
        case {"kind": "manual", "rows": rows} if len(rule) == 3:
            return locks.manual(report, rows)
        case {"kind": "ev", "action": action, "deltaPp": delta,
              "temperature": temperature} if len(rule) == 5:
            return locks.plan(report, action=action, delta_pp=delta, temperature=temperature)
        case {"kind": "aggregate", "action": action, "deltaPp": delta} if len(rule) == 4:
            return locks.aggregate(report, action=action, delta_pp=delta)
        case _:
            raise ValueError("unknown constraint kind or unexpected fields")


def compile_locks(db, rules):
    """Use an authenticated open Study. Read only the decisions named in rules."""
    source = _reference(db)
    if not isinstance(rules, list) or not 1 <= len(rules) <= 1024:
        raise ValueError("provide 1..1024 constraints")
    requests = {}
    for rule in rules:
        if not isinstance(rule, dict) or not isinstance(rule.get("path"), list):
            raise ValueError("expected a constraint object with a path array")
        path = _path(rule["path"])
        if path in requests:
            raise ValueError("expected one rule per decision")
        report = _report(db, rule["path"], source)
        requests[path] = _request(report, rule)
    for path, request in requests.items():
        if request["kind"] == "aggregate" and any(
                requests.get(path[:i], {}).get("actor") == request["actor"]
                for i in range(len(path))):
            raise ValueError("aggregate conflicts with same-seat ancestor")
    return dict(format="riverline-gpu-locks/1", inputSha256=source["inputSha256"],
                referenceManifestSha256=source["manifestSha256"],
                requests=list(requests.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("digest", help="trusted Study manifest SHA-256")
    parser.add_argument("rules", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        rules = _json(args.rules.read_bytes())
        with open_study(args.archive, args.digest) as db:
            result = compile_locks(db, rules)
        data = json.dumps(result, allow_nan=False, separators=(",", ":")).encode()
        if len(data) > 16 << 20:
            raise ValueError("worker lock file exceeds 16 MiB")
        with args.output.open("xb") as fp:
            fp.write(data)
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
