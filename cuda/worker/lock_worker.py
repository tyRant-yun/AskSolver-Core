"""Explicit GPU equilibrium entry point. See NODELOCK.md. No CPU solve fallback."""

import argparse
from contextlib import ExitStack, closing
from hashlib import sha256
import os
from pathlib import Path
import sys
from time import perf_counter as now, sleep
from uuid import uuid4

import audit
from game import (DCFR, FORMAT, HERE, LIMIT, MAX_TIMEOUT_SECONDS, RESERVE, RUNTIME,
                  Game, Tree, check, integer, loads, policy_algorithm, round_limit)
import lock_plan
import reader
import worker

PROTOCOL = "riverline-cuda-lock-worker/1"


def build_hash():
    h = sha256(bytes.fromhex(worker.build_hash()))
    for name in ("lock_worker.py", "lock_plan.py", "lock_training.py", "nodelock.cu",
                 "nodelock.ptx"):
        h.update(name.encode() + b"\0" + sha256((HERE / name).read_bytes()).digest())
    return h.hexdigest()


def prepare(args, input_sha, raw=None):
    requests, identity = lock_plan.read_locks(args.locks, input_sha)
    if args.reference:
        check(args.reference.suffix == reader.ARCHIVE_SUFFIX, "expected reference .rlp")
        with reader.open_session_archive(args.reference) as fp:
            first = reader.file_identity(fp)
            game, tree, algorithm = lock_plan.reference(
                fp, identity["referenceManifestSha256"], input_sha)
            rules, frozen = lock_plan.compile_rules(game, tree, requests, fp)
            check(reader.file_identity(fp) == first, "reference changed while opening")
    else:
        check(raw is not None, "input required")
        game = Game(loads(raw.decode()))
        tree = Tree(game)
        tree.layouts(game.masks, game.cards)
        rules, frozen = lock_plan.compile_rules(game, tree, requests)
        algorithm = None
    extra = sum(rule.size() for rule in rules.values())
    tree.estimate += extra
    identity.update(referenceVerified=bool(args.reference), referenceAlgorithm=algorithm,
                    lockedRows=sum(len(rule.rows) for rule in rules.values()),
                    lockBytes=extra, frozenAncestors=frozen,
                    aggregateUpdate="projected-target-and-conditional-regret/1"
                    if any(r.mass for r in rules.values()) else None)
    return game, tree, requests, rules, identity


def reopen(args):
    check(args.archive.suffix == reader.ARCHIVE_SUFFIX, "expected .rlp")
    with reader.open_session_archive(args.archive) as fp:
        first = reader.file_identity(fp)
        game, tree, summary = reader.metadata(fp, lock_plan.digest(args.manifest))
        _, identity = lock_plan.read_locks(args.locks, summary["inputSha256"])
        lock = summary.get("nodeLock")
        check(type(lock) is dict and all(lock.get(k) == v for k, v in identity.items())
              and lock.get("lockedRows", 0) > 0, "missing or mismatched lock identity")
        if args.reference:
            _, _, requests, rules, expected = prepare(args, summary["inputSha256"])
            check(all(lock.get(k) == v for k, v in expected.items()),
                  "reference identity mismatch")
            targets = lock_plan.validate_output(fp, game, tree, rules, requests)
            check(targets == lock["targets"], "target audit mismatch")
        check(reader.file_identity(fp) == first, "policy changed while opening")
        return summary


def execute(args, cleanup):
    start = now()

    def poll():
        if args.cancel and args.cancel.exists():
            raise worker.Cancelled()
        if now() - start >= args.timeout:
            raise TimeoutError("deadline exceeded")

    integer(args.timeout, MAX_TIMEOUT_SECONDS)
    poll()
    check(args.input.stat().st_size <= worker.MAX_INPUT_BYTES, "oversize input")
    raw = args.input.read_bytes()
    input_sha = sha256(raw).hexdigest()
    game, tree, requests, rules, lock = prepare(args, input_sha, raw)
    cap = integer(args.cap, LIMIT)
    summary = dict(inputSha256=input_sha, nodeLock=lock, **worker.plan(game, tree, cap))
    if args.cmd == "plan":
        return dict(**summary, admission="not-evaluated")

    check(sys.platform == "win32", "Windows x64 required")
    check(args.out.suffix == reader.ARCHIVE_SUFFIX and not args.out.exists(),
          "new .rlp destination required")
    integer(args.rounds, round_limit(0, args.dcfr))
    stage = args.out.with_name(uuid4().hex + ".partial")
    from driver import BudgetedDriver
    from lock_training import LockedSolver
    from monitor import Watch
    from training import Engine

    poll()
    with closing(Watch(poll)) as m, closing(BudgetedDriver()) as d:
        summary["device"] = worker.device(d, m)
        available = min(cap, m.rows[0][0] - RESERVE, d.free_at_start - RESERVE)
        if tree.estimate + RUNTIME > available:
            return dict(**summary, ok=False, code="gpu-out-of-memory", availableBytes=available)
        m.cap = cap
        m.limit = available - RUNTIME
        ranks = audit.Ranks(game)
        summary.update(buildSha256=build_hash(), workerPid=os.getpid(),
                       algorithm=policy_algorithm(0, DCFR if args.dcfr else None))
        engine = Engine(game, ranks, m, d, dcfr=args.dcfr)
        sleep(.25)
        m.check()
        m.baseline = m.stats[-1][1]
        d.check_context()
        with closing(LockedSolver(engine, tree, game.weights, rules)) as solver:
            m.arm(d.bytes["owned"])
            try:
                sleep(.16)
                m.check()
                check(m.stats[-1][2] > 0, "no WDDM samples")
                d.check_context()
                record = solver.run(args.rounds)
                lock.update(restricted=solver.restricted, unlocked=solver.unlocked)
                d.check_context()
                hashes = []
                with stage.open("xb") as fp:
                    cleanup.callback(stage.unlink, missing_ok=True)
                    for p, n in zip(solver.avg, audit.bank_sizes(tree), strict=True):
                        m.check()
                        data = engine.pull(p, n) if n else b""
                        hashes.append(sha256(data).hexdigest())
                        fp.write(data)
                    fp.flush()
                    os.fsync(fp.fileno())
                engine.sample()
                d.check_context()
                summary.update(gpu=record, readbackBytes=d.bytes["diagnostic_readback"])
            finally:
                m.owned = 0

    summary.update(memory=m.result(), contextVerified=True)
    poll()
    audit_start = now()
    with stage.open("r+b") as fp:
        audit.verify(tree, ranks, fp, hashes, args.rounds, poll)
        check(fp.tell() == tree.state // 2 == fp.seek(0, 2), "incomplete policy")
        lock["targets"] = lock_plan.validate_output(fp, game, tree, rules, requests)
        fp.seek(0, 2)
        summary.update(validationSeconds=now() - audit_start, quality="not-evaluated",
                       policyValidated=True, stopReason="iteration-limit",
                       secondsThroughValidation=now() - start)
        manifest = worker.encode(dict(format=FORMAT, outcome="complete", input=raw.decode(),
                                      banks=hashes, summary=summary))
        check(len(manifest) <= 2**22, "oversize archive manifest")
        manifest_sha = reader.write_manifest(fp, manifest)
        fp.flush()
        os.fsync(fp.fileno())
    poll()
    stage.rename(args.out)
    cleanup.pop_all()
    return dict(**summary, manifestSha256=manifest_sha, totalSeconds=now() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    for cmd in ("plan", "solve", "open"):
        p = commands.add_parser(cmd)
        p.add_argument("--locks", type=Path, required=True)
        p.add_argument("--reference", type=Path)
        if cmd == "open":
            p.add_argument("archive", type=Path)
            p.add_argument("--manifest", required=True)
            continue
        p.add_argument("input", type=Path)
        p.add_argument("--cap", type=int, default=LIMIT)
        p.add_argument("--cancel", type=Path)
        p.add_argument("--timeout", type=int, default=worker.DEFAULT_TIMEOUT_SECONDS)
        if cmd == "solve":
            p.add_argument("out", type=Path)
            p.add_argument("--rounds", type=int, default=worker.DEFAULT_ROUNDS)
            p.add_argument("--dcfr", action="store_true")
    args = parser.parse_args()
    try:
        with ExitStack() as cleanup:
            result = reopen(args) if args.cmd == "open" else execute(args, cleanup)
        result.setdefault("ok", True)
    except (KeyboardInterrupt, worker.Cancelled):
        result = dict(ok=False, code="cancelled")
    except Exception as exc:
        code = "timeout" if isinstance(exc, TimeoutError) else "rejected"
        result = dict(ok=False, code=code, message=str(exc))
    print(worker.encode(dict(protocol=PROTOCOL, **result)).decode(), flush=True)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
