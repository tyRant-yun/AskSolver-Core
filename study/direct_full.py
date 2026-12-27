"""Single-process GPU to S3 Full handoff. No temporary physical RLP."""
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter as now

import numpy as np

from . import codec
from .archive import estimate
from .capacity import Budget, FORMAT, MIB, publish
from .parallel_full import Encoder, _quality
from .physical import Physical
from .replay import Replay
from .store import _check, _encode
from .stream import _meta
from .stream_eval import _library


def requirements(tree, train):
    import e6m9
    largest = max(e6m9.words(n)*4 for n, *_ in train.infos)
    return dict(archiveBytes=estimate(tree, "full"),
                reserveBytes=640*MIB + 4*largest,
                taskBytes=largest + 8*tree.units[1] + 48*MIB)


def plan(output, tree, limit, *, budget=None):
    maximum = None if limit is None else limit*MIB
    if budget is None:
        budget = Budget(study_bytes=maximum)
    _check(budget.study_bytes == maximum, "inconsistent Full study limit")
    size = estimate(tree, "full")
    status = budget.plan(output, "full", size)
    _check(not status["reasons"], ", ".join(status["reasons"]))
    return budget, size, encoder_identity()


def encoder_identity():
    # Resolve the actual compression backend before training, independently of
    # the output volume (the input can live on a different drive).
    codec.pack(b"", level=1)
    library = _library()
    build = sha256()
    for name in ("direct_full.py", "parallel_full.py", "stream_eval.py", "codec.py", "system_zstd.py",
                 "archive.py", "capacity.py", "physical.py", "replay.py", "stream.py", "store.py"):
        build.update(sha256(Path(__file__).with_name(name).read_bytes()).digest())
    build.update(sha256(Path(library._name).read_bytes()).digest())
    return build.hexdigest()


def _offsets(tree, encoder):
    """Map the solver's seat-local slot numbers to S3 board-major positions."""
    offsets = [np.empty(n, dtype="<u4") for n in tree.slots]
    rows = encoder.nodes[encoder.nodes[:, 0] == ord("d")]
    for row, (s, slot, card, arity, _) in zip(rows, tree.dec, strict=True):
        _check((row[1], row[2], row[5]) == (s, card, arity), "policy layout mismatch")
        offsets[s][slot] = row[7]
    return offsets


def write(publication, args, plan_info, game, tree, train, ranks, solver, summary, record, poll):
    """Only the CUDA owner pulls. Other threads work on immutable host copies."""
    import e6m9
    from export_fast import Decoder
    from monitor import memory

    begin = now()
    encoder_plan, expected, encoder_hash = plan_info
    sink = publication.enter_context(publish(args.out, "full", expected, encoder_plan, poll))
    decoder = Decoder(game, train, ranks)
    check = solver.e.monitor.check
    rounds = record["rounds"]
    raw = solver.e.pull(solver.avg[0], tree.units[0])
    _check(ranks.lib.valid_bank(raw.buffer_info()[0], len(raw), rounds), "invalid flop policy")
    top = np.empty(len(raw), dtype="<f4")
    cursor = 0
    for n in tree.trunk:
        if n.kind == "d":
            size = len(n.edges)*game.widths[n.seat]
            top[cursor:cursor+size] = np.frombuffer(raw, "<f4", size, n.offset*4)
            cursor += size
    ev, br = Replay(game, tree, top), Replay(game, tree, top)
    encoder = Encoder(tree, ev)
    offsets = _offsets(tree, encoder)
    groups = decoder.orbit.indices if decoder.orbit else list(range(49))
    remaining, packed = Counter(groups), {}
    index, pending = [], deque()
    # Include one packed copy, the dense rows and compressed output. Limit
    # to the host's available commit while CUDA tables remain resident.
    requirements_now = requirements(tree, train)
    allowance = min(5632*MIB, memory()["commit"] - requirements_now["reserveBytes"])
    task = requirements_now["taskBytes"]
    _check(allowance >= task, "insufficient host commit for direct Full")
    threads = min(args.full_workers, allowance//task)

    def encode(group, k, codes):
        policy = decoder.physical(codes, group-1, k, offsets, encoder.length)
        _check(ranks.lib.valid_bank(policy.ctypes.data, len(policy), rounds), "invalid average")
        return encoder.evaluate(group, policy, direct=True)

    def consume():
        group, future = pending.popleft()
        sums, frames = future.result()
        ev.sums += sums[0]
        br.sums += sums[1]
        for river, (frame, digest) in enumerate(frames):
            sink.write_block(frame)
            index.append([group, river, len(frame), digest])

    prepared = now()
    transfer = 0.
    read_bytes = len(raw)*4
    with ThreadPoolExecutor(threads) as pool:
        for group, k in enumerate(groups, 1):
            check()
            if k not in packed:
                start = now()
                packed[k] = solver.e.pull(solver.avg[k+1], e6m9.words(train.infos[k][0]))
                transfer += now()-start
                read_bytes += len(packed[k])*4
            pending.append((group, pool.submit(encode, group, k, packed[k])))
            remaining[k] -= 1
            if not remaining[k]:
                del packed[k]
            if len(pending) == threads:
                consume()
        while pending:
            check()
            consume()

    data, quality = _quality(game, top, tree, ev, br)
    target = args.target_half_pct
    _check(quality["halfPct"] >= 0, "invalid physical quality")
    target_met = None if target is None else quality["halfPct"] <= target
    difference = max(abs(record[k]-x) for k, x in zip(
        ("bb_ev", "sb_ev", "bb_br", "sb_br"), quality["evBb"]+quality["brBb"], strict=True))
    _check(difference < .0002, "physical GPU/FP64 mismatch")
    sink.write_block(data)
    index.append([0, 0, len(data), sha256(data).hexdigest()])
    _check(len(index) == 2402, "incomplete direct study")
    meta = dict(_meta(game, tree, dict(summary, gpu=record, manifestSha256=None)),
                storage=FORMAT, storageMode="full")
    # No RLP exists. Never advertise an RLP pin to the lock bridge.
    source = meta["provenance"]
    del source["manifestSha256"]
    source.update(producer="gpu-direct-full/1", buildSha256=summary["buildSha256"],
                  encoderSha256=encoder_hash, quality=quality, targetHalfPct=target,
                  qualityTargetMet=target_met,
                  blocksSha256=sha256(_encode(index)).hexdigest())
    errors = dict.fromkeys(("strategy", "normalization", "evBb", "eq", "actionEvBb"), 0.)
    manifest = sink.finish(dict(storageMode="full", meta=meta, layout="physical",
                                blocks=index, maximumError=errors))
    written = now()
    # A physical boundary crossing is a valid candidate only after a
    # complete byte-authentication pass. It never meets the requested target.
    verify = args.audit or target_met is False
    if verify:
        progress = getattr(args, "export_progress", None)
        if progress is not None:
            progress("audit")
        with Physical(sink.fp.name, manifest) as db:
            db.verify(check)
    check()
    return dict(manifestSha256=manifest, mode="full", gameId=meta["gameId"],
                nodes=tree.nodes, archiveBytes=sink.tell(), quality=quality,
                maximumError=errors, gpuMaxDeltaBb=difference, workers=threads,
                pipeline="gpu-direct-full/1", qualityTargetMet=target_met, representativeBanks=len(remaining),
                policyReadbackBytes=read_bytes, encoderSha256=encoder_hash,
                prepareSeconds=prepared-begin, readbackSeconds=transfer,
                evaluateAndWriteSeconds=written-prepared, archiveVerified=verify,
                archiveByteVerified=verify, archiveSemanticVerified=False,
                verifySeconds=now()-written if verify else 0.0,
                seconds=now()-begin)
