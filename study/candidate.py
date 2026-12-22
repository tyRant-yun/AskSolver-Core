"""One pinned, single-job Compact CPU Study candidate. Windows x64 only."""
import argparse
import ctypes
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from cuda.worker import game
from . import blocks, compact, stream_eval
from .stream import _shapes

PROTOCOL = "compact-study/1"
MODE = "s2-reference"
MIB = 1 << 20
ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("study/candidate.py", "study/compact.py", "study/public_tree.py", "study/blocks.py",
           "study/stream.py", "study/stream_eval.py", "study/stream_eval.cpp", "study/model.py",
           "study/stream_reader.py", "study/store.py", "study/rlp.py", "cuda/worker/game.py",
           "cuda/worker/native.cpp", "study/reports.py", "study/view.py", "study/inspection.py")


class Failure(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def manifest(exe):
    info = subprocess.check_output([exe, "--describe"], timeout=10).decode().strip()
    match = re.fullmatch(r"compact-study/1 source=([a-f0-9]{40}) average=physical-average/1 "
                         r"rounds=1000 bits=8,16,32", info)
    if not match:
        raise Failure("handshake")
    library = Path(stream_eval._library()._name)
    return dict(protocol=PROTOCOL, sourceCommit=match[1], executableSha256=digest(exe),
                sources={name: digest(ROOT / name) for name in SOURCES},
                evaluatorSha256=digest(library), evaluatorFile=library.name,
                frame="riverline-flop-capacity/1", policy="physical-average/1",
                modes=[MODE], storage=blocks.FORMAT, maxRounds=1000, bits=[8, 16, 32],
                nodeLock=False, resume=False, guardedJobStdin=False)


def authenticate(args):
    data = args.manifest.read_bytes()
    if sha256(data).hexdigest() != args.pin:
        raise Failure("manifest-pin")
    expected = game.loads(data)
    if digest(args.exe) != expected["executableSha256"]:
        raise Failure("binary-pin")
    if any(digest(ROOT / name) != expected["sources"][name] for name in SOURCES):
        raise Failure("adapter-pin")
    library = ROOT / "target" / "study" / expected["evaluatorFile"]
    if digest(library) != expected["evaluatorSha256"]:
        raise Failure("evaluator-pin")
    if manifest(args.exe) != expected:
        raise Failure("handshake")
    return expected


def capacity(tree, native, disk, limit):
    """Conservative admission for this explicit lossless reference path only."""
    trunk, bank = [4 * sum(math.prod(s) for s in shape) for shape in _shapes(tree)]
    raw = trunk + 49*bank
    spool = 4 * (tree.turn_cells + tree.river_cells)
    chunks = (raw + 4*blocks.FLOATS - 1) // (4*blocks.FLOATS) + 150
    index = chunks*96 + MIB
    persistent = raw + chunks*1024 + index
    template = 128*MIB + tree.n*1024 + tree.map_bytes
    # Layouts + input bank + outputs + finite masks + host board scorer.
    evaluate = template + 2*max(trunk, bank) + 1177*sum(tree.widths)*40
    queue = 8*2*(4*blocks.FLOATS+1024)
    encode = evaluate + queue + index*6
    reopen = template + 32*MIB + index*12
    train = int(native["banks"]) + int(native["workspace"])
    replay = int(native["replay"])
    # Rust is gone before evaluation. The controller drops its template before
    # training. Scratch includes a bounded witness, row maps and writer buffer.
    restore = 32*MIB
    host = 96*MIB
    peak = max(train + max(replay, restore) + host, encode, reopen)
    available = int(native["budget"])
    need_disk = spool + persistent + 128*MIB

    def entry(need, have):
        return dict(required=need, available=have, deficit=max(0, need-have))

    checks = dict(memory=entry(peak, available), disk=entry(need_disk, disk),
                  archive=entry(persistent, limit), index=entry(index, blocks.MAX_INDEX))
    trainable = train <= available
    blocked = [k for k, v in checks.items() if v["deficit"]]
    return dict(mode=MODE, native=native, canTrain=trainable, canExport=not blocked,
                canReopen=reopen <= available and index <= blocks.MAX_INDEX,
                canComplete=not blocked, blocked=blocked, memoryBound=native["bound"],
                checks=checks, trainBytes=train, replayBytes=replay, restoreBytes=restore,
                controllerBytes=host, evaluationBytes=evaluate, encoderQueueBytes=queue,
                reopenBytes=reopen, templateBytes=template, indexBound=index, spoolBytes=spool,
                planeBytes=raw, largestBankBytes=max(trunk, bank), archiveBound=persistent,
                physicalActionSlots=tree.turn_cells+tree.river_cells, nodes=tree.nodes,
                publicDecisions=sum(mult * sum(n.kind == "d" for n in nodes)
                                    for mult, nodes in ((1, tree.trunk), (49, tree.group))),
                publicActions=sum(mult * sum(len(n.edges) for n in nodes if n.kind == "d")
                                  for mult, nodes in ((1, tree.trunk), (49, tree.group))),
                advice=[{"memory": "free RAM or raise the explicit cap",
                         "disk": "choose a larger volume", "archive": "review reference quota",
                         "index": "requires a different writer"}[key] for key in blocked])


def available():
    # Same RAM / commit reserves as compact_cpu::headroom (Windows x64).
    data = (ctypes.c_uint64 * 8)()
    data[0] = ctypes.sizeof(data)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(data)):
        raise Failure("memory-sample")
    free, commit = data[2], data[4]
    return min(max(0, free-max(free//8, 768*MIB)),
               max(0, commit-max(commit//8, 1024*MIB))) & ~65535


def recheck(quote, room, free_disk, phase):
    remaining = quote["archiveBound"] + 128*MIB
    if phase == "train":
        remaining += quote["spoolBytes"]
    if free_disk < remaining:
        raise Failure("disk")
    if room < quote["checks"]["memory"]["required"] and phase == "train":
        raise Failure("memory")
    if phase == "save" and room < max(quote["reopenBytes"], quote["evaluationBytes"]
                                      + quote["encoderQueueBytes"] + 6*quote["indexBound"]):
        raise Failure("memory")


def worker(args, frame, folder, rounds, emit):
    cmd = [args.exe, "study-v1", str(args.bits), str(args.threads), str(rounds),
           args.memory, args.symmetry, str(args.time_ms), str(args.target),
           str(args.interval), "1"]
    native = {}
    stats = {}
    with subprocess.Popen(cmd, cwd=folder, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
        try:
            # The native guard runs before stdin. A rejected frame can break
            # either write or the buffered close. Drain its diagnostic first.
            broken = False
            try:
                with proc.stdin as pipe:
                    broken = pipe.write(frame) != len(frame)
            except BrokenPipeError:
                broken = True
            for line in proc.stdout:
                text = line.decode("ascii", "replace").strip()
                fields = dict(re.findall(r"(\w+)=(\[[^\]]*\]|\S+)", text))
                if text.startswith("compact/2 "):
                    native = fields
                    emit(stage="native", census=fields)
                elif text.startswith("Error:"):
                    if "memory-limit" in text and native and not rounds:
                        continue
                    for token, error in (("thread-limit", "thread-limit"),
                                         ("argument outside bounds", "arguments"),
                                         ("invalid target", "arguments"),
                                         ("cannot attach process", "memory-guard"),
                                         ("cannot create job", "memory-guard"),
                                         ("cannot set process", "memory-guard"),
                                         ("cannot verify process", "memory-guard"),
                                         ("memory", "memory"), ("resource", "topology"),
                                         ("limit", "capacity"), ("output", "disk"),
                                         ("mismatch", "numerical"), ("numerical", "numerical")):
                        if token in text:
                            raise Failure(error)
                    raise Failure("input-or-unsupported")
                elif fields:
                    stats.update(fields)
                    emit(stage="quality" if "checked" in fields else
                         "iteration" if "iteration" in fields else "solver", data=fields)
            status = proc.wait()
            if broken:
                raise Failure("worker-pipe")
            if status and not (not rounds and native.get("admitted") == "false"):
                raise Failure("worker")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    if not native or int(native["bits"]) != args.bits:
        raise Failure("protocol")
    return native, stats


def plan(args, frame, folder, emit):
    native, _ = worker(args, frame, folder, 0, emit)
    try:
        g, tree = compact.geometry(frame)
    except (ValueError, TypeError, OverflowError):
        return dict(native=native, canTrain=int(native["banks"])+int(native["workspace"]) <=
                    int(native["budget"]), canExport=False, canReopen=False, canComplete=False,
                    blocked=["unsupported-template"])
    if tree.nodes != int(native["nodes"]) or g.widths != [int(native[k]) for k in ("oop", "ip")]:
        raise Failure("topology")
    result = capacity(tree, native, shutil.disk_usage(folder).free, args.archive_bytes)
    if native["admitted"] == "true":
        result["topologySha256"] = compact.witness(tree, folder / "topology.tsv")
    return result


def run(args, frame, emit):
    if len(frame) > 256*1024:
        raise Failure("input-size")
    if args.mode != MODE:
        raise Failure("unsupported-mode")
    dest = args.output.absolute()
    if os.path.lexists(dest):
        raise Failure("already-exists")
    with TemporaryDirectory(dir=dest.parent) as temp:
        folder = Path(temp)
        preview = folder / "plan"
        preview.mkdir()
        quote = plan(args, frame, preview, emit)
        emit(stage="preflight", result=quote)
        if args.action == "plan":
            return
        if not quote["canComplete"]:
            raise Failure(quote["blocked"][0])

        def refresh(phase):
            room = available()
            disk = shutil.disk_usage(folder).free
            emit(stage="resources", phase=phase, memory=room, disk=disk)
            recheck(quote, room, disk, phase)

        refresh("train")
        _, stats = worker(args, frame, folder, args.rounds, emit)
        if digest(folder / "topology.tsv") != quote["topologySha256"]:
            raise Failure("topology")
        if (folder / "policy.f32").stat().st_size != quote["spoolBytes"]:
            raise Failure("policy-length")
        refresh("save")
        provenance = dict(sourceCommit=args.source, candidateSha256=args.pin,
                          exeSha256=digest(args.exe), bits=args.bits, threads=args.threads,
                          rounds=int(stats["rounds"]), stop=stats["stop"], targetCbb=args.target,
                          evCbb=json.loads(stats["physical_ev"]), brCbb=json.loads(stats["physical_br"]),
                          halfCbb=float(stats["half_cbb"]), symmetry=args.symmetry,
                          targetMet=args.target > 0 and float(stats["half_cbb"]) <= args.target,
                          solverTargetMet=stats["target_met"] == "true")
        stage = folder / "study.rls"
        try:
            receipt = compact.save_reference(frame, folder, stage, provenance, emit)
        except ValueError as exc:
            raise Failure("verification") from exc
        if receipt["archiveBytes"] > args.archive_bytes:
            raise Failure("archive")
        emit(stage="publish")
        # Publish without replacement, on the same filesystem.
        if os.name == "nt":
            os.rename(stage, dest)
        else:
            os.link(stage, dest)
        del receipt["planeHashes"]
        emit(stage="saved", result=receipt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["seal", "describe", "plan", "run"])
    p.add_argument("exe", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("--pin")
    p.add_argument("--request-id", required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--bits", type=int, choices=(8, 16, 32), default=16)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--memory", default="auto")
    p.add_argument("--archive-bytes", type=int, default=1024*MIB)
    p.add_argument("--symmetry", choices=["iso", "full"], default="iso")
    p.add_argument("--target", type=float, default=0.)
    p.add_argument("--interval", type=int, default=10)
    p.add_argument("--time-ms", type=int, default=0)
    p.add_argument("--cancel-file", type=Path)
    p.add_argument("--mode", default=MODE)
    args = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", args.request_id):
        p.error("invalid request ID")
    args.exe = args.exe.resolve()

    def emit(**event):
        if event["stage"] not in ("saved", "failed", "sealed") and args.cancel_file and args.cancel_file.exists():
            raise Failure("cancelled")
        print(json.dumps(dict(protocol=PROTOCOL, requestId=args.request_id, **event),
                         allow_nan=False), flush=True)

    try:
        if args.action == "seal":
            data = json.dumps(manifest(args.exe), sort_keys=True).encode()
            with args.manifest.open("xb") as fp:
                fp.write(data)
            emit(stage="sealed", pin=sha256(data).hexdigest())
            return 0
        info = authenticate(args)
        args.source = info["sourceCommit"]
        emit(stage="handshake", result=info)
        if args.action == "describe":
            return 0
        if (not args.output or not 1 <= args.rounds <= 1000 or not 0 <= args.time_ms <= 86400000
                or not 0 <= args.target <= 1000000 or not 1 <= args.interval <= 1000
                or not 1 <= args.threads <= 64 or args.archive_bytes < 0):
            raise Failure("arguments")
        run(args, sys.stdin.buffer.read(256*1024+1), emit)
        return 0
    except KeyboardInterrupt:
        code = "cancelled"
    except Failure as err:
        code = err.code
    except FileExistsError:
        code = "already-exists"
    except (OSError, subprocess.SubprocessError) as exc:
        code = "disk" if getattr(exc, "errno", None) == 28 else "io-or-launch"
    except MemoryError:
        code = "memory"
    except (ValueError, TypeError, KeyError, OverflowError):
        code = "invalid-data"
    emit(stage="failed", code=code)
    return 1


if __name__ == "__main__":
    sys.exit(main())
