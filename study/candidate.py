"""One pinned, single-job Compact CPU Study candidate. Windows x64 only."""
import argparse
import ctypes
from hashlib import sha256
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import monotonic

from cuda.worker import game
from . import blocks, compact, stream_eval, archive, audit_s3
from .capacity import Budget, FORMAT, LIMITS
from . import frozen_policy, cpu_frozen, storage_target
from .stream import _shapes

PROTOCOL = "compact-study/2"
MODE = "compact"
MIB = 1 << 20
ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("study/cpu_frozen.py", "study/frozen_source.py", "study/storage_target.py", "study/policy_archive.py", "study/policy_view.py", "study/policy_views.py", "study/policy_equity.py", "study/policy_hybrid.py", "study/policy_lock.py", "study/policy_lock_cli.py", "study/policy_window.py", "study/policy_window_view.py", "study/frozen_policy.py", "study/parallel_full.py", "study/archive.py", "study/audit_s3.py", "study/capacity.py", "study/codec.py",
           "study/physical.py", "study/remaining.py", "study/replay.py", "study/policy_codec.hpp",
           "study/system_zstd.py", "study/candidate.py", "study/compact.py", "study/public_tree.py", "study/blocks.py",
           "study/stream.py", "study/stream_eval.py", "study/stream_eval.cpp", "study/model.py",
           "study/stream_reader.py", "study/store.py", "study/rlp.py", "cuda/worker/game.py",
           "cuda/worker/native.cpp", "study/reports.py", "study/view.py", "study/inspection.py",
           "study/analysis.py", "study/decoded.py", "study/cards.py")


class Failure(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def manifest(exe):
    info = subprocess.check_output([exe, "--describe-v2"], timeout=10).decode().strip()
    match = re.fullmatch(r"compact-study/2 source=([a-f0-9]{40}) average=physical-average/2 "
                         r"rounds=1000 bits=8,16,32 streets=3,4,5", info)
    if not match:
        raise Failure("handshake")
    library = Path(stream_eval._library()._name)
    return dict(protocol=PROTOCOL, sourceCommit=match[1], executableSha256=digest(exe),
                sources={name: digest(ROOT / name) for name in SOURCES},
                evaluatorSha256=digest(library), evaluatorFile=library.name,
                frame="riverline-current/2", streets=["flop", "turn", "river"], policy="physical-average/2",
                modes=list(LIMITS), defaultMode=MODE, storage=FORMAT, maxRounds=1000, bits=[8, 16, 32],
                nodeLock=False, resume=False, guardedJobStdin=False,
                frozenSourceProtocol="asksolver-frozen-policy-source/1",
                storageTargetProtocol="asksolver-storage-target/1",
                storageTargetProfiles=[storage_target.FULL,storage_target.STANDARD,storage_target.COMPACT,storage_target.POLICY],
                storagePolicyStreets=["flop","turn","river"],
                freezeRecovery=cpu_frozen.FORMAT)


def storage_capabilities(exe, source):
    """Actual host-only probe: native describe and installed evaluator, no training."""
    from inspect import signature
    from .policy_archive import save_policy
    info=manifest(exe)
    if info["sourceCommit"]!=source or "frozen_source" not in signature(save_policy).parameters:
        raise Failure("storage-capability-mismatch")
    library=stream_eval._library()
    if not all(hasattr(library,name) for name in ("full_policy_bank","full_policy_cancel_bank")):
        raise Failure("storage-capability-mismatch")
    encodings=["physical-average/2"]
    try:
        packed=subprocess.check_output([exe,"--describe-packed-v1"],timeout=10).decode().strip()
    except (OSError,subprocess.SubprocessError,UnicodeError):
        packed=None
    if packed==f"compact-study-packed/1 source={source} average={frozen_policy.FORMAT} rounds=1000 bits=8,16,32 streets=3,4,5":
        encodings.append(frozen_policy.FORMAT)
    return dict(protocol=info["storageTargetProtocol"],frozenSourceProtocol=info["frozenSourceProtocol"],
                freezeRecovery=info["freezeRecovery"],storageTargetProfiles=info["storageTargetProfiles"],
                storagePolicyStreets=info["storagePolicyStreets"],
                sourceEncodings=encodings,sourceCommit=source,executableSha256=info["executableSha256"],
                evaluatorSha256=info["evaluatorSha256"],evaluatorFile=info["evaluatorFile"],sources=info["sources"])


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


def shared_save_buffers(tree, trunk, bank, template, queue, index):
    """Conservative live-buffer accounting for the shared S3 writer.

    Every size is a byte estimate from public geometry, not measured RSS.
    Keep source, decoder, and codec allocations distinct from training.
    """
    width = sum(tree.widths)
    top_policy, group_policy = (4 * n for n in tree.units)
    # The group physical raw spool contains no more cells than dense policy.
    # Group and root layouts retain one int32 slot per action cell, plus
    # int64 per-node row/size/offset maps covered by templateBytes.
    sections = [[0, 0] for _ in range(49)]
    for n in tree.group:
        i = n.card + 1
        sections[i][0] += 8 * width
        if n.kind == "d":
            sections[i][1] += 4 * len(n.edges) * tree.widths[n.seat]
    turn_value, turn_policy = sections[0]
    front = turn_value + 2*turn_policy
    river = max((v + 2*p for v, p in sections[1:]), default=0)
    max_section_policy = max((p for _, p in sections), default=0)
    # Layout.indices constructs arange/repeat before their sum is stored.
    # Current-street evaluate_current and shared writer each own a Layout.
    layout_slots = (2 if tree.groups in (0, 48) else 1) * (
        group_policy + 2*max_section_policy) + 3*top_policy
    # Raw producer and Replay keep entry reach and frontier sums alive.
    # Each frontier row can hold both seats in FP64; Python's frontier
    # construction can also retain per-trunk-leaf reach arrays.
    frontier = 16 * tree.ntrunk * width + 32 * len(tree.frontier) * width
    # Evaluator keeps per-board sorted Hand vectors and a depth-first
    # recurrence's reach, policy, child-value and statistics vectors.
    max_edges = max((len(n.edges) for nodes in (tree.trunk, tree.group)
                     for n in nodes if n.kind == "d"), default=1)
    max_depth = max((n.depth for nodes in (tree.trunk, tree.group) for n in nodes), default=0)
    depth = max(32, max_depth + 2)  # direct recipes don't retain traversal depth
    native_stack = 16 * depth * width * (max_edges + 10)
    root_boards = 1177 * width * 40
    group_boards = 49 * width * 40
    # Keep a reserve for transient input trunk, dense top, and evaluate's
    # physical top; compact.source releases its initial raw copy. Use a phase max so root
    # work is not charged simultaneously with a completed group.
    shared = template + queue + index*6 + frontier + layout_slots + 3*top_policy
    # Producer peak: source dense B + physical raw R (<= P); raw is freed
    # before yielding to the encoder. Quantized replay holds source dense B,
    # copied policy P and decoded V + P = 2*B, but no physical raw bank.
    # Encoded policy byte buffers can retain 2*P
    # (codec.policy's explicit allocation) plus 64 bytes per river.
    codes = 2*group_policy + 48*64
    # Front packing gathers/shuffles then concatenates inputs and compresses;
    # during residual encoding, advanced indexes, float deltas, int64
    # positions and packed distances coexist for one river, not 48.
    # 16 framed-bank equivalents covers those temporary arrays/byte copies.
    # Zstandard/Python allocator overhead remains a reservation, not a hard
    # process RSS guarantee; retain the legacy fixed queue/base allowances.
    codec_scratch = max(4*front, 2*front + 16*river)
    if tree.groups in (0, 48):
        # Current streets never encode residuals; raw plus dense output,
        # possible audited replay and policy compression coexist.
        group_live = max(bank + group_policy, 2*bank + 4*group_policy)
    else:
        group_live = max(bank + group_policy, 2*bank + codes + codec_scratch)
    group_peak = shared + group_live + group_boards + native_stack
    # Root is lossless FP32. Raw/shuffle/concatenate/compressed arrays and
    # retained root values bound this different stage; no active group.
    root_peak = shared + 5*trunk + root_boards + native_stack
    serial = max(group_peak, root_peak)
    # Private parallel encoders hold their result frames until consumed.
    # Bound compressed residual payload with raw worst-case distance/value
    # codes (8 bytes/cell), policy packets and framing in addition to
    # source+decoded bank. Also retain old 8-bank reserve where larger.
    packet_hold = 3*bank + 2*group_policy + 48*128
    per_task = max(8*bank, 2*bank + codes + codec_scratch + packet_hold)
    per_task += group_boards + native_stack + 8*(len(tree.frontier)+1)*width + 64*MIB
    # While workers run, the producer may still be evaluating a raw bank
    # before yield. A not-yet-enqueued dense producer bank is covered by a
    # task slot, while the producer's physical raw is separate.
    parallel_shared = shared + group_policy + group_boards + native_stack
    return dict(serial=serial, group=group_peak, root=root_peak, shared=shared,
                parallelShared=parallel_shared, parallelTask=per_task,
                sourceRawBankBytes=group_policy, layoutSlotBytes=layout_slots,
                codecScratchBytes=codec_scratch, retainedPolicyCodeBytes=codes,
                nativeStackBytes=native_stack, rootBoardBytes=root_boards,
                frontierBytes=frontier)


def policy_capacity(tree,native,disk,limit,*,threads,native_export,resume):
    """Bound strategy-only writer/readback independently of valued S3 planes."""
    from .policy_archive import CHUNK
    slots=tree.turn_cells+tree.river_cells
    raw=4*slots
    chunks=(raw+CHUNK-1)//CHUNK
    estimate=raw+chunks*(CHUNK//255+1024)+MIB
    spool=slots*(int(native["bits"])//8 if native_export else 4)
    descriptor=frozen_policy.MAX_DESCRIPTOR if native_export else 0
    # Exact source length, conservative host geometry/metadata and bounded
    # codec queue. Later value materialization has a separate admission.
    template=128*MIB+tree.n*1024+tree.map_bytes
    index=chunks*256+MIB
    root_policy=4*tree.units[0]
    reopen=template+96*MIB+12*index+3*root_policy
    room=int(native["budget"])
    worker_bytes=16*MIB  # level1, no inline numerical/replay pass
    serial=template+64*MIB+worker_bytes+index*6
    workers=2 if threads>=2 and serial+worker_bytes<=room else 1
    encode=serial+(workers-1)*worker_bytes
    train=int(native["banks"])+int(native["workspace"])
    replay=int(native["replay"])
    peak=max(encode,reopen) if resume else max(train+max(replay,32*MIB)+96*MIB,encode,reopen)
    need_disk=estimate if resume else estimate+spool+descriptor
    checks={k:dict(required=n,available=h,deficit=max(0,n-h)) for k,n,h in (
        ("memory",peak,room),("disk",need_disk,disk),("archive",estimate,limit if limit is not None else disk),("index",index,blocks.MAX_INDEX))}
    blocked=[k for k,v in checks.items() if v["deficit"]]
    return dict(mode="compact",native=native,estimatedBytes={"policy-lossless-1":estimate},
        audit=False,auditBytes=0,encoderWorkers=workers,saveBytes=encode,serialSaveBytes=serial,
        peakBytes=peak,targetBytes=LIMITS["compact"],aboveTarget=estimate>LIMITS["compact"],
        canTrain=train<=room,canExport=not blocked,canReopen=reopen<=room and index<=blocks.MAX_INDEX,
        canComplete=not blocked,blocked=blocked,checks=checks,memoryBound=native["bound"],
        trainBytes=train,replayBytes=replay,restoreBytes=32*MIB,controllerBytes=96*MIB,
        evaluationBytes=0,encoderQueueBytes=workers*worker_bytes,reopenBytes=reopen,templateBytes=template,
        indexBound=index,spoolBytes=spool,nativeSpoolDescriptorBytes=descriptor,archiveEstimate=estimate,
        temporaryPeakBytes=need_disk,largestBankBytes=CHUNK,planeBytes=raw,physicalActionSlots=slots,
        nodes=tree.nodes,publicDecisions=sum(mult*sum(n.kind=="d" for n in nodes) for mult,nodes in ((1,tree.trunk),(tree.groups,tree.group))),
        publicActions=sum(mult*sum(len(n.edges) for n in nodes if n.kind=="d") for mult,nodes in ((1,tree.trunk),(tree.groups,tree.group))),
        sourceSpoolEncoding=frozen_policy.FORMAT if native_export else "physical-average/2",
        **({"recoveredSource":True} if resume else {}))


def capacity(tree, native, disk, limit, mode=MODE, *, audit=True, threads=1, native_export=False, resume=False,strategy_only=False):
    """Estimate concurrent live buffers separately from the disk target."""
    if strategy_only:
        return policy_capacity(tree,native,disk,limit,threads=threads,native_export=native_export,resume=resume)
    trunk, bank = [4 * sum(math.prod(s) for s in shape) for shape in _shapes(tree)]
    raw = trunk + tree.groups*bank
    physical_slots = tree.turn_cells + tree.river_cells
    width = int(native["bits"])//8 if native_export else 4
    spool = width * physical_slots
    descriptor = frozen_policy.MAX_DESCRIPTOR if native_export else 0
    # Reader temporarily holds one packed group beside the unchanged FP32
    # evaluator input, plus a bounded source hash scan. Train and save remain
    # distinct phases, with Rust released before Python consumes the spool.
    native_decode = width*max(tree.units)+8*MIB if native_export else 0
    estimates = {k: archive.estimate(tree, k) for k in LIMITS}
    index = MIB
    persistent = estimates[mode]
    template = 128*MIB + tree.n*1024 + tree.map_bytes
    # Layouts + input bank + outputs + finite masks + host board scorer.
    evaluate = template + 2*max(trunk, bank) + 1177*sum(tree.widths)*40
    queue = 8*2*(4*blocks.FLOATS+1024)
    encode = evaluate + queue + index*6
    workers = 1
    shared = shared_save_buffers(tree, trunk, bank, template, queue, index)
    # Preserve the established Full flop fast encoder admission separately.
    # The shared path must cover each additional known live buffer.
    if audit or mode != "full" or tree.groups != 49:
        encode = max(encode, shared["serial"])
    serial_save_bytes = encode
    # Audit retains one more physical bank/slot map while replay is live.
    audit_bytes = encode + max(trunk, bank) + 12*max(tree.units) if audit else 0
    parallel_group_bytes = 0
    if not audit and mode in ("standard", "compact") and tree.groups == 49:
        # Bounded overlap: producer builds one dense raw bank, workers each
        # retain at most one input/decoded bank, policy codes, private frames,
        # residual scratch and one physical showdown preparation.  Eight dense
        # bank equivalents is deliberately conservative for two concurrently
        # live groups; actual capacity never assumes beneficial parallelism.
        parallel_group_bytes = max(8*bank + 49*sum(tree.widths)*80 + 64*MIB,
                                   shared["parallelTask"])
        # Never loosen the established optional-overlap admission based on
        # an estimate. Keep old shared reserve where it is more conservative.
        reserve = max(template + 2*trunk + 1177*sum(tree.widths)*40 + queue + index*6,
                      shared["parallelShared"])
        room = min(int(native["budget"]), encode+1536*MIB)
        # Small banks measured slower with parallel worker overhead. Preserve
        # the established serial admission when two safe banks don't fit.
        if threads >= 2 and bank >= 2*MIB and reserve+2*parallel_group_bytes+native_decode <= room:
            workers = 2
            encode = max(encode, reserve+workers*parallel_group_bytes)
    if not audit and mode == "full" and tree.groups == 49:
        # Fit parallel raw, dense and encoded banks within the existing
        # single-job allowance. The encoder also caps outstanding bytes.
        task = 12*tree.units[1] + 64*MIB
        reserve = template + 2*trunk + 1177*sum(tree.widths)*40
        room = min(int(native["budget"]), 1536*MIB)
        workers = min(threads, 8, max(1, (room-reserve-native_decode)//task))
        encode = reserve + workers*task
    encode += native_decode
    serial_save_bytes += native_decode
    if audit:
        audit_bytes += native_decode
    # Fresh root readback reconstructs geometry and can inflate a lossless
    # root block. Reader cache plus compressed+decoded copies are live here.
    reopen = template + 32*MIB + index*12 + 3*trunk
    train = int(native["banks"]) + int(native["workspace"])
    replay = int(native["replay"])
    # Rust is gone before evaluation. The controller drops its template before
    # training. Scratch includes a bounded witness, row maps and writer buffer.
    restore = 32*MIB
    host = 96*MIB
    peak = max(encode, audit_bytes, reopen) if resume else max(train + max(replay, restore) + host, encode, audit_bytes, reopen)
    available = int(native["budget"])
    # A durable source is already present and counted by the library; a
    # resumed writer only needs newly allocated target bytes.
    need_disk = persistent if resume else spool + descriptor + persistent

    def entry(need, have):
        return dict(required=need, available=have, deficit=max(0, need-have))

    checks = dict(memory=entry(peak, available), disk=entry(need_disk, disk),
                  archive=entry(persistent, limit if limit is not None else disk), index=entry(index, blocks.MAX_INDEX))
    trainable = train <= available
    blocked = [k for k, v in checks.items() if v["deficit"]]
    return dict(mode=mode, native=native, estimatedBytes=estimates, auditBytes=audit_bytes,
                audit=audit, encoderWorkers=workers, parallelGroupBytes=parallel_group_bytes,
                sharedSaveBuffers=shared,
                saveBytes=encode, serialSaveBytes=serial_save_bytes if mode != "full" else encode, peakBytes=peak, targetBytes=LIMITS[mode], aboveTarget=persistent>LIMITS[mode], canTrain=trainable, canExport=not blocked,
                canReopen=reopen <= available and index <= blocks.MAX_INDEX,
                canComplete=not blocked, blocked=blocked, memoryBound=native["bound"],
                checks=checks, trainBytes=train, replayBytes=replay, restoreBytes=restore,
                controllerBytes=host, evaluationBytes=evaluate, encoderQueueBytes=queue,
                reopenBytes=reopen, templateBytes=template, indexBound=index, spoolBytes=spool,
                temporaryPeakBytes=need_disk, **({"recoveredSource":True} if resume else {}), planeBytes=raw, largestBankBytes=max(trunk, bank), archiveEstimate=persistent,
                **(dict(sourceSpoolEncoding=frozen_policy.FORMAT, nativeSpoolDecodeBytes=native_decode,
                        nativeSpoolDescriptorBytes=descriptor) if native_export else {}),
                physicalActionSlots=tree.turn_cells+tree.river_cells, nodes=tree.nodes,
                publicDecisions=sum(mult * sum(n.kind == "d" for n in nodes)
                                    for mult, nodes in ((1, tree.trunk), (tree.groups, tree.group))),
                publicActions=sum(mult * sum(len(n.edges) for n in nodes if n.kind == "d")
                                  for mult, nodes in ((1, tree.trunk), (tree.groups, tree.group))),
                advice=[{"memory": "free RAM or raise the explicit cap",
                         "disk": "choose a larger volume", "archive": "review explicit storage quota",
                         "index": "requires a different writer"}[key] for key in blocked])


def serial_if_headroom_changed(quote, room, mode, audit):
    if (not audit and mode in ("standard", "compact") and quote["encoderWorkers"] > 1 and
            room < quote["saveBytes"] and room >= quote["serialSaveBytes"]):
        quote.update(encoderWorkers=1, saveBytes=quote["serialSaveBytes"])
        return True
    return False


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
    remaining = quote["archiveEstimate"]
    if phase == "train":
        remaining += quote["spoolBytes"] + quote.get("nativeSpoolDescriptorBytes",0)
    if free_disk < remaining:
        raise Failure("disk")
    if room < quote["checks"]["memory"]["required"] and phase == "train":
        raise Failure("memory")
    if phase == "save" and room < max(quote["saveBytes"], quote["auditBytes"], quote["reopenBytes"]):
        raise Failure("memory")


def worker(args, frame, folder, rounds, emit):
    cmd = [args.exe, "study-packed-v1" if getattr(args,"native_export",False) else "study-v2", str(args.bits), str(args.threads), str(rounds),
           args.memory, args.symmetry, str(args.time_ms), str(args.target),
           str(args.interval), "1" if args.audit else "0"]
    if getattr(args, "quality_cadence", "fixed-target") == "adaptive-v1":
        cmd.extend(("adaptive-v1", str(args.quality_max_gap)))
    native = {}
    stats = {}
    cadence_rounds, cadence_triggers = [], []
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
                    if rounds:
                        emit(stage="allocate")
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
                    if "checked" in fields and getattr(args, "quality_cadence", "fixed-target") == "adaptive-v1":
                        try:
                            cadence_rounds.append(int(fields["checked"]))
                            trigger = fields["check_trigger"]
                            if trigger not in ("initial", "final", "scheduled", "budget"):
                                raise ValueError("unknown adaptive check trigger")
                            cadence_triggers.append(trigger)
                        except (KeyError, ValueError) as exc:
                            raise Failure("quality-cadence-receipt") from exc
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
    if getattr(args, "quality_cadence", "fixed-target") == "adaptive-v1" and rounds:
        stats["quality_checked_rounds"] = cadence_rounds
        stats["quality_check_triggers"] = cadence_triggers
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
    result = capacity(tree, native, shutil.disk_usage(folder).free, args.archive_bytes, args.mode,
                      audit=args.audit, threads=args.threads, native_export=getattr(args,"native_export",False),
                      strategy_only=getattr(args,"target_intent",None) is not None and args.target_intent["profile"]==storage_target.POLICY)
    result.update(startStreet=game.STREETS[len(g.board)-3], hands=g.widths,
                  activeThreads=1 if len(g.board) == 5 else args.threads)
    if getattr(args, "quality_cadence", "fixed-target") == "adaptive-v1":
        result["qualityCadence"] = dict(profile="adaptive-v1", interval=args.interval,
                                       maxGap=args.quality_max_gap, targetCbb=args.target)
    witness_bytes = sum(p.stat().st_size for p in folder.iterdir() if p.is_file())
    budget = replace(args.budget, library_bytes=args.library_bytes + witness_bytes)
    result["library"] = budget.plan(args.output, args.mode, result["archiveEstimate"])
    result["library"]["libraryBytes"] -= witness_bytes
    result["library"]["libraryLimitBytes"] = args.library_bytes
    if result["library"]["reasons"] and not result["blocked"]:
        result["blocked"].append("library")
        result.update(canComplete=False, canExport=False)
    front_raw = 8*(tree.units[0] + tree.ntrunk*sum(g.widths))
    if (getattr(args,"target_intent",None) is None or args.target_intent["profile"]!=storage_target.POLICY) and (
            max(tree.units) >= 1 << 28 or front_raw > 128*MIB
            or len(g.board) == 4 and 4*tree.units[1] > 128*MIB):
        result["blocked"].append("format")
        result.update(canComplete=False, canExport=False, canReopen=False)
    if native["admitted"] == "true":
        result["topologySha256"] = compact.witness(tree, folder / "topology.tsv")
    return result


def run(args, frame, emit):
    # The desktop adapter constructs a SimpleNamespace without CLI defaults.
    args.audit = getattr(args, "audit", False)
    args.native_export = getattr(args, "native_export", False)
    args.quality_cadence = getattr(args, "quality_cadence", "fixed-target")
    args.quality_max_gap = getattr(args, "quality_max_gap", None)
    if args.quality_cadence == "adaptive-v1":
        if (not 0 < args.target <= 1000000 or type(args.quality_max_gap) is not int
                or not args.interval <= args.quality_max_gap <= 1000):
            raise Failure("quality-cadence-arguments")
        if args.action!="resume":
            try:
                cadence = subprocess.check_output([args.exe, "--describe-cadence"], timeout=10).decode().strip()
            except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
                raise Failure("quality-cadence-handshake") from exc
            if cadence != "compact-quality-cadence/1 profiles=no-target,fixed-target,adaptive-v1 adaptive-max-gap=1000":
                raise Failure("quality-cadence-handshake")
    elif args.quality_cadence != "fixed-target" or args.quality_max_gap is not None:
        raise Failure("quality-cadence-arguments")
    if args.native_export and args.action!="resume":
        try:
            info = subprocess.check_output([args.exe,"--describe-packed-v1"], timeout=10).decode().strip()
        except (OSError,subprocess.SubprocessError,UnicodeError) as exc:
            raise Failure("packed-handshake") from exc
        if info != f"compact-study-packed/1 source={args.source} average={frozen_policy.FORMAT} rounds=1000 bits=8,16,32 streets=3,4,5":
            raise Failure("packed-handshake")
    if len(frame) > 256*1024:
        raise Failure("input-size")
    if frame.startswith(b"riverline-current/2\n"):
        lines = frame.split(b"\n")
        skip = lines[1].count(b",") - 2
        if not 0 <= skip <= 2 or len(lines) != 11-skip:
            raise Failure("input-street")
        lines[0] = b"riverline-flop-capacity/1"
        frame = b"\n".join(lines[:7] + [b"-"]*skip + lines[7:])
    if args.mode not in LIMITS:
        raise Failure("unsupported-mode")
    intent=getattr(args,"target_intent",None)
    if intent is not None:
        try:
            expected=storage_target.target_intent(intent["profile"],
                byte_audit=intent["audit"]=="independent-full",quality_audit=intent["qualityAudit"])
            g,_=compact.geometry(frame)
            start_street=game.STREETS[len(g.board)-3]
            profile=storage_target.target_expectation(expected["profile"],"cpu",start_street)
            if (expected!=intent or profile["mode"]!=args.mode or intent["qualityAudit"]!=args.audit
                    or intent["profile"] not in (storage_target.FULL,storage_target.STANDARD,storage_target.COMPACT,storage_target.POLICY)
                    or (args.action!="plan" and getattr(args,"freeze_dir",None) is None)):
                raise ValueError("target intent mismatch")
        except (KeyError,TypeError,ValueError) as exc:
            raise Failure("unsupported-target-intent") from exc
    elif getattr(args,"freeze_dir",None) is not None or args.action=="resume":
        raise Failure("target-intent-required")
    dest = args.output.absolute()
    if os.path.lexists(dest):
        raise Failure("already-exists")
    root = (args.library or dest.parent).resolve()
    args.budget = Budget(library=root, library_bytes=args.library_bytes, study_bytes=args.archive_bytes)
    emit(stage="planning", rounds=args.rounds, bits=args.bits, mode=args.mode)
    with cpu_frozen.job_folder(args,dest,root) as (folder,durable):
        recovery = None
        if args.action == "resume":
            recovered_at=monotonic()
            recovery,g,tree = cpu_frozen.restore(args,frame,folder)
            recovery_open_seconds=monotonic()-recovered_at
            native=dict(recovery["native"])
            native["budget"]=min(int(native["budget"]),available())
            quote=capacity(tree,native,shutil.disk_usage(folder).free,args.archive_bytes,args.mode,
                           audit=args.audit,threads=args.threads,native_export=args.native_export,resume=True,
                           strategy_only=intent["profile"]==storage_target.POLICY)
            quote.update(startStreet=recovery["provenance"]["startStreet"],
                         activeThreads=recovery["provenance"]["activeThreads"],
                         topologySha256=recovery["provenance"]["topologySha256"])
            quote["library"]=args.budget.plan(dest,args.mode,quote["archiveEstimate"])
            if quote["library"]["reasons"]:
                quote["blocked"].append("library")
                quote.update(canComplete=False,canExport=False)
        else:
            preview = folder / "plan"
            preview.mkdir()
            quote = plan(args, frame, preview, emit)
            if durable or intent is not None:
                # Durable frozen inputs are persistent library bytes. Reserve
                # source + archive + source receipt (separate from per-study cap).
                reserved=(quote["spoolBytes"]+quote.get("nativeSpoolDescriptorBytes",0)+cpu_frozen.MAX_RECEIPT+
                          sum(p.stat().st_size for p in preview.iterdir() if p.is_file()))
                q=replace(args.budget,study_bytes=None).plan(dest,args.mode,quote["archiveEstimate"]+reserved)
                quote["durableLibrary"]=q
                if q["reasons"]:
                    quote["blocked"].append("library")
                    quote.update(canComplete=False,canExport=False)
        if intent is not None:
            quote["targetIntent"]=intent
            quote["targetExpectation"]=profile
        emit(stage="preflight", result=quote)
        if args.action == "plan":
            return
        if not quote["canComplete"]:
            raise Failure(quote["blocked"][0])

        def refresh(phase):
            room = available()
            disk = shutil.disk_usage(folder).free
            if phase == "save":
                args.save_timings.update(admission_room_bytes=room, admission_disk_bytes=disk,
                                         planned_encoder_workers=quote["encoderWorkers"])
            if phase == "save" and serial_if_headroom_changed(quote, room, args.mode, args.audit):
                # The finished training must not be discarded merely because
                # other applications consumed optional overlap headroom.
                args.save_timings["memory_fallback"] = 1
                emit(stage="resources", phase=phase, memory=room, disk=disk,
                     encoderWorkers=1, encoderFallback="memory-headroom")
            else:
                emit(stage="resources", phase=phase, memory=room, disk=disk,
                     encoderWorkers=quote["encoderWorkers"])
            recheck(quote, room, disk, phase)

        if recovery is not None:
            provenance = recovery["provenance"]
            args.native_timings = recovery["nativeTimings"]
            args.save_timings = {"source_recovery_open_wall_s":recovery_open_seconds}
            recovery_sha = args.recovery_sha256
            emit(stage="frozen-recovered", result=dict(receipt=recovery["receipt"],
                 receiptSha256=recovery["receiptSha256"],recoverySha256=recovery_sha))
        else:
            refresh("train")
            _, stats = worker(args, frame, folder, args.rounds, emit)
            args.native_timings = {key: float(stats[key]) for key in
                                   ("prepare_s", "train_s", "checks_s", "audit_s", "replay_and_final_s", "freeze_s",
                                    "step_s", "final_quality_s")
                                   if key in stats and math.isfinite(float(stats[key]))}
            args.save_timings = {}
            emit(stage="evaluate")
            if digest(folder / "topology.tsv") != quote["topologySha256"]:
                raise Failure("topology")
            if args.native_export:
                try:
                    packed = frozen_policy.PackedPhysicalPolicy(folder, quote["physicalActionSlots"], args.bits)
                except (ValueError,OSError) as exc:
                    raise Failure("policy-length") from exc
                if (packed.metadata["bytes"] != quote["spoolBytes"] or (folder/"policy.f32").exists()
                        or stats.get("freeze_bytes") != str(quote["spoolBytes"])
                        or stats.get("freeze_bits") != str(args.bits)):
                    raise Failure("policy-length")
            elif (folder / "policy.f32").stat().st_size != quote["spoolBytes"]:
                raise Failure("policy-length")
            provenance = dict(sourceCommit=args.source, candidateSha256=args.pin,
                              exeSha256=digest(args.exe), bits=args.bits, threads=args.threads,
                              rounds=int(stats["rounds"]), stop=stats["stop"], targetCbb=args.target,
                              evCbb=json.loads(stats.get("physical_ev", stats["ev"])),
                              brCbb=json.loads(stats.get("physical_br", stats["br"])),
                              trainingEvCbb=json.loads(stats["ev"]), trainingBrCbb=json.loads(stats["br"]),
                              experimentalPrecision=args.bits == 8, startStreet=quote["startStreet"],
                              activeThreads=quote["activeThreads"], auditRequested=args.audit,
                              scoreSource="physical" if "physical_ev" in stats else "training",
                              halfCbb=float(stats["half_cbb"]), symmetry=args.symmetry,
                              targetMet=args.target > 0 and float(stats["half_cbb"]) <= args.target,
                              solverTargetMet=stats["target_met"] == "true")
            if args.native_export:
                provenance["policySourceEncoding"] = frozen_policy.FORMAT
            if args.quality_cadence == "adaptive-v1":
                try:
                    if (stats["quality_profile"] != args.quality_cadence
                            or int(stats["quality_interval"]) != args.interval
                            or int(stats["quality_max_gap"]) != args.quality_max_gap
                            or float(stats["quality_target_cbb"]) != args.target
                            or int(stats["quality_time_ms"]) != args.time_ms
                            or int(stats["final_checked_round"]) != provenance["rounds"]
                            or not 1 <= int(stats["quality_checks"]) <= provenance["rounds"]
                            or stats["final_quality_reused"] not in ("true", "false")):
                        raise ValueError("adaptive cadence receipt mismatch")
                    trace = list(stats["quality_checked_rounds"])
                    triggers = list(stats["quality_check_triggers"])
                    reused = stats["final_quality_reused"] == "true"
                    if (not trace or trace[0] != 1 or len(trace) != len(triggers)
                            or trace[-1] > provenance["rounds"]
                            or reused != (trace[-1] == provenance["rounds"])):
                        raise ValueError("invalid adaptive check trace")
                    if not reused:
                        trace.append(provenance["rounds"])
                        triggers.append("final-audit")
                    if (len(trace) != int(stats["quality_checks"])
                            or any(not 1 <= b-a <= args.quality_max_gap for a,b in zip(trace,trace[1:]))):
                        raise ValueError("adaptive check gap/count mismatch")
                    provenance["qualityCadence"] = dict(
                        profile="adaptive-v1", interval=args.interval,
                        maxGap=args.quality_max_gap, targetCbb=args.target,
                        timeMs=args.time_ms, checks=int(stats["quality_checks"]),
                        finalCheckedRound=int(stats["final_checked_round"]),
                        finalReused=reused, checkedRounds=trace, checkTriggers=triggers)
                except (KeyError, ValueError, TypeError) as exc:
                    raise Failure("quality-cadence-receipt") from exc
            if durable:
                capture_started=monotonic()
                try:
                    recovery,recovery_sha=cpu_frozen.seal(args,frame,folder,provenance,quote["native"],
                        args.native_timings,lambda: bool(args.cancel_file and args.cancel_file.exists()))
                except InterruptedError as exc:
                    raise Failure("cancelled") from exc
                args.save_timings["source_capture_wall_s"]=monotonic()-capture_started
                provenance=recovery["provenance"]
                emit(stage="frozen", result=dict(receipt=recovery["receipt"],
                     receiptSha256=recovery["receiptSha256"],recoverySha256=recovery_sha))
        if durable:
            provenance=dict(provenance,frozenSource=recovery["receipt"],
                            frozenSourceSha256=recovery["receiptSha256"])
        refresh("save")
        checks = dict(audited=args.audit, quality=None, maxRootErrorCbb=None)
        target_proof={}

        def verify_target(path, manifest):
            # Inspect the actual complete temporary target *inside* the writer's
            # atomic lease. A failed root/profile/explicit byte-audit must never
            # promote the candidate to its final public path.
            if not durable:
                return
            from .frozen_source import bind_consumed_policy
            from .store import open_study
            from .policy_archive import open_policy
            from .capacity import directory
            tick=monotonic()
            with open(path,"rb") as fp:
                stored,_,_=directory(fp,manifest)
            policy_only=intent["profile"]==storage_target.POLICY
            reader=open_policy if policy_only else open_study
            with reader(path,manifest) as db:
                node=db.policy_summary([]) if policy_only else db.summary([])
                if policy_only:
                    if node["ev"]!=[None,None] or node["eq"]!=[None,None]:
                        raise Failure("verification")
                    for seat in (0,1):
                        page=db.policy_page([],seat)
                        if not page["rows"] or any(row["ev"] is not None or row["eq"] is not None for row in page["rows"]):
                            raise Failure("verification")
                if (db.meta["gameId"]!=recovery["receipt"]["gameId"] or node["board"]!=db.meta["game"]["board"]
                        or db.meta["provenance"]["frozenSourceSha256"]!=recovery["receiptSha256"]):
                    raise Failure("verification")
                args.save_timings["fresh_root_summary_s"]=monotonic()-tick
                verified=False
                if intent["audit"]=="independent-full":
                    tick=monotonic()
                    def check():
                        if args.cancel_file and args.cancel_file.exists():
                            raise Failure("cancelled")
                    verified=db.verify(check)
                    args.save_timings["fresh_full_readback_s"]=monotonic()-tick
                    if not verified:
                        raise Failure("verification")
                consumed=recovery["receipt"]["logicalPolicyBytes"]
                binding=bind_consumed_policy(recovery["receipt"],db.meta["provenance"]["policySha256"],consumed)
                if any(db.meta["provenance"].get(key) != value for key,value in binding.items()):
                    raise Failure("verification")
                witness=dict(profile=intent["profile"],mode=db.meta["storageMode"],layout=stored["layout"],
                    strategyEncoding=db.meta["strategyEncoding"],valueCoverage=profile["valueCoverage"],
                    frozenSourceSha256=recovery["receiptSha256"],physicalPolicySha256=binding["physicalPolicySha256"],
                    verification=dict(byteScope="full-readback" if verified else "writer-index",
                        numericAudit="independent-physical-fp64" if checks["quality"] is not None else "not-independent",
                        rootReadback=True,indexedOnAccess=True))
                target_proof.update(binding,targetWitness=storage_target.verify_target_facets(intent,witness,
                    recovery["receipt"],start_street=quote["startStreet"],
                    consumed_policy_sha256=binding["physicalPolicySha256"],consumed_policy_bytes=consumed),
                    logicalPolicyBytesConsumed=consumed,readback="full-readback" if verified else "root-verified-not-full-scan")

        def verify(path, digest):
            if not args.audit:
                verify_target(path,digest)
                emit(stage="publish")
                return
            emit(stage="verify")
            audit_provenance = provenance
            if args.native_export:
                # Rebind the independent replay to the exact source captured
                # by the writer; don't silently accept a changed private spool.
                from .store import open_study
                with open_study(path, digest) as published_candidate:
                    frozen = published_candidate.meta["provenance"]
                    pins = {k:frozen[k] for k in ("policySha256", "nativePolicySha256",
                            "nativePolicyDescriptorSha256", "nativePolicy")}
                audit_provenance = dict(provenance, **pins)
            with compact.source(frame, folder, audit_provenance,
                                cancel=lambda: bool(args.cancel_file and args.cancel_file.exists())) as inputs:
                checks["provenance"] = inputs[2]["provenance"]
                quality = audit_s3.audit_inputs(inputs, [(path, digest)],
                                               lambda group: emit(stage="replay", bank=group))
            ref = quality["source"]
            error = max(abs(100*x-y) for k in ("ev", "br")
                        for x, y in zip(ref[k], provenance[k+"Cbb"], strict=True))
            if error > .005:
                raise Failure("numerical")
            checks.update(quality=quality, maxRootErrorCbb=error)
            verify_target(path,digest)
            emit(stage="publish")

        # Only the actual current spool, created in our private directory,
        # is temporary and outside the persistent library quota.
        temporary = 0 if durable else sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
        budget = replace(args.budget, library_bytes=args.library_bytes+temporary)
        save_started = monotonic()
        try:
            options = dict(budget=budget,
                           cancel=(lambda: args.cancel_file.exists()) if args.cancel_file else None,
                           progress=lambda i, n: emit(stage="write", completed=i, total=n))
            if intent is not None and intent["profile"]==storage_target.POLICY:
                from .policy_archive import save_policy
                receipt=save_policy(frame,folder,dest,provenance,**options,workers=quote["encoderWorkers"],
                                    frozen_source=recovery["receipt"],validate=verify)
            elif not args.audit and args.mode == "full" and quote["startStreet"] == "flop":
                receipt = compact.save_full(frame, folder, dest, provenance, **options,
                                            workers=quote["encoderWorkers"],quality_response=not durable,
                                            validate=verify_target if durable else None,publishing=lambda: emit(stage="publish"))
            else:
                receipt = compact.save_shared(frame, folder, dest, provenance, **options,
                                              mode=args.mode, validate=verify, audit=args.audit,
                                              workers=quote["encoderWorkers"], timings=args.save_timings,
                                              byte_audit=False if durable else None,
                                              activity=lambda **data: emit(stage="save-progress", data=data))
        except InterruptedError as exc:
            raise Failure("cancelled") from exc
        except ValueError as exc:
            if any(word in str(exc) for word in ("capacity", "limit", "disk")):
                raise Failure("storage-limit") from exc
            raise Failure("verification") from exc
        finally:
            args.save_timings["save_total_wall_s"] = monotonic()-save_started
        receipt.update(checks)
        receipt.setdefault("saveTimings", {}).update(args.save_timings)
        receipt["nativeTimings"] = args.native_timings
        if args.native_export:
            receipt["nativeFreezeRead"]["freezeSeconds"] = float(args.native_timings["freeze_s"])
        if durable:
            if not target_proof or target_proof["physicalPolicySha256"]!=receipt["provenance"]["policySha256"]:
                raise Failure("verification")
            receipt.update(target_proof,recoverySha256=recovery_sha,sourceRetained=True,targetIntent=intent,
                           sourceQuality=cpu_frozen.quality(recovery["provenance"]))
        emit(stage="saved", result=receipt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["seal", "describe", "plan", "run", "resume"])
    p.add_argument("exe", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("--pin")
    p.add_argument("--request-id", required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--bits", type=int, choices=(8, 16, 32), default=16)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--memory", default="auto")
    p.add_argument("--archive-bytes", type=int)
    p.add_argument("--library", type=Path)
    p.add_argument("--library-bytes", type=int, default=50*1024*MIB)
    p.add_argument("--symmetry", choices=["iso", "full"], default="iso")
    p.add_argument("--target", type=float, default=0.)
    p.add_argument("--interval", type=int, default=10)
    p.add_argument("--quality-cadence", choices=("fixed-target","adaptive-v1"), default="fixed-target")
    p.add_argument("--quality-max-gap", type=int, help="required for adaptive-v1")
    p.add_argument("--time-ms", type=int, default=0)
    p.add_argument("--cancel-file", type=Path)
    p.add_argument("--mode", default=MODE)
    p.add_argument("--target-intent",type=json.loads,help="explicit versioned target intent JSON")
    p.add_argument("--freeze-dir",type=Path,help="explicit private durable source directory inside the library")
    p.add_argument("--frozen-receipt-sha256",help="trusted prior source receipt digest, required for resume")
    p.add_argument("--recovery-sha256",help="trusted prior recovery record digest, required for resume")
    p.add_argument("--native-export", action="store_true",
                   help="opt-in native-width physical average transport; archives retain existing modes")
    p.add_argument("--audit", action="store_true",
                   help="run independent physical and decoded-policy checks before publication")
    args = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", args.request_id):
        p.error("invalid request ID")
    args.exe = args.exe.resolve()

    started = monotonic()

    def emit(**event):
        if event["stage"] not in ("saved", "cancelled", "failed", "sealed", "frozen", "frozen-recovered") and args.cancel_file and args.cancel_file.exists():
            raise Failure("cancelled")
        print(json.dumps(dict(protocol=PROTOCOL, requestId=args.request_id,
                              elapsedMs=int((monotonic()-started)*1000), **event),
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
                or not 1 <= args.threads <= 64 or args.library_bytes < 0
                or (args.archive_bytes is not None and args.archive_bytes < 0)):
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
    fields = {"saveTimings": args.save_timings} if hasattr(args, "save_timings") else {}
    if hasattr(args, "native_timings"):
        fields["nativeTimings"] = args.native_timings
    emit(stage="cancelled" if code == "cancelled" else "failed", code=code, **fields)
    return 1


if __name__ == "__main__":
    sys.exit(main())
