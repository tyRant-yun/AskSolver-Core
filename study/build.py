"""Produce one complete, bounded study from a spec or a verified worker strategy."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from . import locks, rlp
from .evaluate import reports
from .model import at
from .solve import solve
from .storage import save_rows


def _digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def _json(data):
    obj = json.loads(data, object_pairs_hook=_unique)
    _digest(obj)  # reject NaN and Infinity, including overflow
    return obj


def _path(value):
    if not isinstance(value, list) or any(type(step) not in (int, str) for step in value):
        raise ValueError("expected a path array with action indices or deal cards")
    return tuple(value)


def compile_locks(game, policy, rules):
    """Bind each relative rule to the reference, before any policy changes."""
    if not isinstance(rules, list) or not rules:
        raise ValueError("provide a nonempty array of constraints")
    by_path = {}
    for rule in rules:
        if not isinstance(rule, dict):
            raise ValueError("expected a constraint object")
        path = _path(rule["path"])
        if path in by_path or at(game, path).kind != "decision":
            raise ValueError("expected one rule per decision")
        by_path[path] = rule
    requests = {}
    for report in reports(game, policy):
        path = tuple(report["path"])
        if path not in by_path:
            continue
        spec = by_path[path]
        kind = spec["kind"]
        keys = {"path", "kind"}
        if kind == "manual":
            keys.add("rows")
            req = locks.manual(report, spec["rows"])
        elif kind in ("ev", "aggregate"):
            keys.update(("action", "deltaPp"))
            args = dict(action=spec["action"], delta_pp=spec["deltaPp"])
            if kind == "ev":
                keys.add("temperature")
                req = locks.plan(report, temperature=spec["temperature"], **args)
            else:
                req = locks.aggregate(report, **args)
        else:
            raise ValueError("unknown constraint kind")
        if set(spec) != keys:
            raise ValueError("unexpected constraint fields")
        requests[path] = req
        if len(requests) == len(rules):
            break
    return [requests[path] for path in by_path]


def produce(output, game, policy, *, train=0, rules=None, rounds=0, mode="equilibrium",
            storage="standard", **options):
    """Optionally train the reference, apply a batch of constraints, and publish."""
    if any(type(n) is not int or n < 0 for n in (train, rounds)):
        raise ValueError("iterations must be nonnegative integers")
    if (rules is None) != (rounds == 0) or (rules is None and mode != "equilibrium"):
        raise ValueError("a constrained run requires both --locks and positive --rounds")
    source = game.source
    if source["absoluteReach"] <= 0:
        raise ValueError("selected source path is unreachable")
    game_id = game.identity()
    # Cross-board aggregation retains the same betting line and menus.
    # Physical deals still belong to the strict game identity above.
    context_id = _digest([source["contextId"], [
        step if type(step) is int else "deal" for step in source["prefix"]]])
    results = {}
    if train:
        policy, results["reference"] = solve(game, policy, [], rounds=train, mode="equilibrium")
    requests = []
    if rules is not None:
        requests = compile_locks(game, policy, rules)
        policy, results["solution"] = solve(game, policy, requests, rounds=rounds, mode=mode)

    meta = {
        "gameId": game_id, "contextId": context_id,
        "game": {"board": game.root.board, "potBb": game.pot,
                 "paidBb": game.root.paid, "hands": game.hands,
                 "weights": [list(map(float, side)) for side in game.weights]},
        "provenance": source, "analysis": "riverline-policy-evaluation/1",
        "scope": "complete-subtree", "currency": "bb", "referenceRounds": train,
        "units": {"amount": "cbb", "ev": "display-bb", "quality": "centred-bb",
                  "frequency": "fraction", "equity": "fraction"},
        "mode": mode if requests else ("equilibrium" if train else "fixed-policy"),
        "rounds": results.get("solution", {}).get("rounds", train),
        "rules": rules or [], "constraints": requests,
        "quality": results, "capabilities": ["strategy", "eq", "ev", "actionEv", "reports"],
    }
    saved = save_rows(output, meta, reports(game, policy), mode=storage, **options)
    return {**saved, "gameId": game_id, "nodes": source["nodes"],
            "mode": meta["mode"], "quality": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--spec", type=Path, help="worker game JSON, uniform initial policy")
    group.add_argument("--rlp", type=Path, help="frozen input policy")
    parser.add_argument("--manifest", help="trusted RLP manifest digest")
    parser.add_argument("--algorithm", help="expected RLP algorithm")
    parser.add_argument("--prefix", default="[]", help="root path as a JSON array")
    parser.add_argument("--train", type=int, default=0, help="solve reference for N rounds")
    parser.add_argument("--locks", type=Path, help="JSON rules relative to the window")
    parser.add_argument("--mode", choices=("response", "equilibrium"), default="equilibrium")
    parser.add_argument("--rounds", type=int, default=0, help="constrained run iterations")
    parser.add_argument("--storage", choices=("standard", "compact", "full"), default="standard")
    args = parser.parse_args()
    if args.spec and (args.algorithm or args.manifest):
        parser.error("--manifest and --algorithm apply only to --rlp")
    if args.rlp and not args.manifest:
        parser.error("--rlp requires a trusted --manifest")
    try:
        if args.output.exists():
            raise FileExistsError("output already exists")
        prefix = _path(_json(args.prefix))
        rules = _json(args.locks.read_bytes()) if args.locks else None
        if args.locks and rules is None:
            raise ValueError("empty locks")
        if args.spec:
            game, policy = rlp.from_spec(_json(args.spec.read_bytes()), prefix)
        else:
            game, policy = rlp.load(args.rlp, args.manifest, prefix, algorithm=args.algorithm)
        result = produce(args.output, game, policy, train=args.train, rules=rules,
                         rounds=args.rounds, mode=args.mode, storage=args.storage)
        print(json.dumps(result, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
