"""One process per command. stdout is one JSON result. No CPU solve route."""

import argparse
import ctypes as C
import json
import os
import sys
from contextlib import ExitStack, closing
from hashlib import sha256
from pathlib import Path
from time import perf_counter as now
from time import sleep
from uuid import UUID, uuid4

import audit
from build import DLL
from game import (
    ALGORITHM,
    FORMAT,
    HERE,
    LIMIT,
    MAGIC,
    RESERVE,
    RUNTIME,
    Game,
    Tree,
    check,
    integer,
    half_metadata,
    loads,
)

PROTOCOL = "riverline-cuda-worker/1"


class Cancelled(Exception):
    pass


def encode(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode()


def build_hash():
    h = sha256()
    runtime = [
        HERE / (name + ".py")
        for name in (
            "worker",
            "driver",
            "game",
            "training",
            "monitor",
            "audit",
            "build",
            "reader",
        )
    ]
    for f in sorted([*runtime, *(HERE / "kernels").glob("*.ptx"), DLL]):
        h.update(f.name.encode() + b"\0" + sha256(f.read_bytes()).digest())
    return h.hexdigest()


def device(d, monitor):
    from driver import Int, P, call

    name = C.create_string_buffer(128)
    uuid = C.create_string_buffer(16)
    version = Int()
    call("cuDeviceGetName", [P, Int, Int], name, 128, d.device)
    call("cuDeviceGetUuid", [P, Int], uuid, d.device)
    call("cuDriverGetVersion", [C.POINTER(Int)], C.byref(version))
    key = "GPU-" + str(UUID(bytes=uuid.raw))
    nv = C.create_string_buffer(96)
    check(
        monitor.lib.nvmlDeviceGetUUID(monitor.gpu, nv, 96) == 0
        and nv.value.decode() == key,
        "NVML and CUDA devices differ",
    )
    return dict(
        name=name.value.decode(),
        uuid=key,
        driverApi=version.value,
        cudaFreeBytes=d.free_at_start,
        nvmlFreeBytes=monitor.rows[0][0],
    )


def plan(game, t, cap):
    return dict(
        publicNodes=t.nodes,
        handCounts=game.widths,
        fp32TableBytes=t.fp32_state,
        scratchBytes=t.workspace,
        staticBytes=t.static,
        mapBytes=t.map_bytes,
        descriptorBytes=t.descriptors,
        estimatedGpuBufferBytes=t.estimate,
        runtimeMarginBytes=RUNTIME,
        reserveBytes=RESERVE,
        limitBytes=cap,
        **(half_metadata(t) if t.half_average else {}),
    )


def execute(args, cleanup):
    start = now()

    def poll():
        if args.cancel and args.cancel.exists():
            raise Cancelled("cancel requested")
        if now() - start >= args.timeout:
            raise TimeoutError("deadline exceeded")

    poll()
    integer(args.timeout, 86400)
    check(args.input.stat().st_size <= 512 * 1024, "oversize request")
    raw = args.input.read_bytes()
    game = Game(loads(raw.decode("utf-8")))
    t = Tree(game, half_average=args.river_average == "binary16")
    cap = integer(args.cap, LIMIT)
    summary = dict(inputSha256=sha256(raw).hexdigest(), **plan(game, t, cap))
    if args.cmd == "plan":
        return dict(**summary, admission="not-evaluated")
    from driver import BudgetedDriver
    from monitor import Watch
    from training import Engine, Solver, ptr

    if args.cmd == "solve":
        integer(args.rounds, t.max_rounds)
        check(sys.platform == "win32", "Windows x64 required")
        check(
            args.out.suffix == ".rlp" and not args.out.exists(),
            "new .rlp destination required",
        )
        stage = args.out.with_name(uuid4().hex + ".partial")
    poll()
    with closing(Watch(poll)) as m, closing(BudgetedDriver()) as d:
        summary["device"] = device(d, m)
        available = min(cap, m.rows[0][0] - RESERVE, d.free_at_start - RESERVE)
        if t.estimate + RUNTIME > available:
            return dict(
                **summary, ok=False, code="gpu-out-of-memory", availableBytes=available
            )
        if args.cmd == "preflight":
            return dict(**summary, admission="estimated", availableBytes=available)
        m.cap = cap
        m.limit = available - RUNTIME
        t.layouts(game.masks, game.cards)
        ranks = audit.Ranks(game)
        summary.update(
            buildSha256=build_hash(), algorithm=ALGORITHM, workerPid=os.getpid()
        )
        e = Engine(game, ranks, m, d)
        sleep(0.25)
        m.check()
        m.baseline = m.stats[-1][1]
        d.check_context()
        with closing(Solver(e, t, game.weights)) as solver:
            m.arm(d.bytes["owned"])
            try:
                sleep(0.16)
                m.check()
                check(m.stats[-1][2] > 0, "no WDDM samples")
                d.check_context()
                record = solver.run(args.rounds)
                d.check_context()
                hashes = []
                with stage.open("xb") as fp:
                    cleanup.callback(stage.unlink, missing_ok=True)
                    for p, n, cut in zip(solver.avg, audit.bank_sizes(t), solver.average_cuts, strict=True):
                        m.check()
                        if t.half_average:
                            def pull_chunk(offset, count):
                                m.check()
                                return e.pull_bytes(ptr(p, offset), count)

                            hashes.append(audit.write_half_bank(
                                fp, n, cut, pull_chunk, ranks.lib.expand_half, poll
                            ))
                        else:
                            data = e.pull(p, n) if n else b""
                            hashes.append(sha256(data).hexdigest())
                            fp.write(data)
                    fp.flush()
                    os.fsync(fp.fileno())
                e.sample()
                d.check_context()
                summary.update(gpu=record, readbackBytes=d.bytes["diagnostic_readback"])
            finally:
                m.owned = 0
    summary["memory"] = m.result()
    summary["contextVerified"] = True
    poll()
    audit_start = now()
    with stage.open("r+b") as fp:
        audit.verify(t, ranks, fp, hashes, args.rounds, poll)
        check(fp.tell() == t.fp32_state // 2 == fp.seek(0, 2), "incomplete policy")
        summary.update(
            validationSeconds=now() - audit_start,
            quality="not-evaluated",
            policyValidated=True,
            stopReason="iteration-limit",
            secondsThroughValidation=now() - start,
        )
        manifest = encode(
            dict(
                format=FORMAT,
                outcome="complete",
                input=raw.decode(),
                banks=hashes,
                summary=summary,
            )
        )
        fp.write(
            manifest
            + sha256(manifest).digest()
            + len(manifest).to_bytes(8, "little")
            + MAGIC
        )
        fp.flush()
        os.fsync(fp.fileno())
    # Windows rename is atomic within the directory and refuses existing files.
    # No fallible validation, device shutdown or archive writes after publication.
    poll()
    stage.rename(args.out)
    cleanup.pop_all()
    return dict(
        **summary,
        manifestSha256=sha256(manifest).hexdigest(),
        totalSeconds=now() - start,
    )


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="cmd", required=True)
    for cmd in ("plan", "preflight", "solve"):
        p = commands.add_parser(cmd)
        p.add_argument("input", type=Path)
        p.add_argument("--cap", type=int, default=LIMIT)
        p.add_argument("--cancel", type=Path)
        p.add_argument("--timeout", type=int, default=600)
        p.add_argument("--river-average", choices=("fp32", "binary16"), default="fp32")
        if cmd == "solve":
            p.add_argument("out", type=Path)
            p.add_argument("--rounds", type=int, default=256)
    for cmd in ("open", "query", "serve"):
        p = commands.add_parser(cmd)
        p.add_argument("archive", type=Path)
        p.add_argument("--manifest", required=(cmd == "serve"))
        if cmd == "query":
            p.add_argument("path")
            p.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    def emit(result):
        print(encode(dict(protocol=PROTOCOL, **result)).decode(), flush=True)

    try:
        if args.cmd == "serve":
            from reader import serve

            serve(args, sys.stdin.buffer, emit)
            return 0
        if args.cmd in ("open", "query"):
            from reader import reopen

            result = reopen(args)
        else:
            with ExitStack() as cleanup:
                result = execute(args, cleanup)
        result.setdefault("ok", True)
    except (KeyboardInterrupt, Cancelled):
        result = dict(ok=False, code="cancelled")
    except Exception as exc:
        code = "timeout" if isinstance(exc, TimeoutError) else "rejected"
        result = dict(ok=False, code=code, message=str(exc))
    emit(result)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
