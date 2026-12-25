"""Compact CPU frozen-policy bridge. No training, archive codec or product routing."""
from contextlib import contextmanager
from hashlib import file_digest, sha256
from itertools import chain
import re
from os import fstat
from time import perf_counter

import numpy as np

from cuda.worker import game
from . import blocks, rlp
from .model import Game, Node
from .public_tree import VERSION, DIRECT, study_game, study_tree
from .store import open_study
from .stream import _shapes
from .stream_eval import evaluate, _read
from .frozen_policy import FORMAT as PACKED_FORMAT, DATA as PACKED_DATA, PackedPhysicalPolicy


def geometry(frame):
    if len(frame) > 256 * 1024 or not frame.endswith(b"\n"):
        raise ValueError("bad input length")
    header, board, pot, stack, minimum, left, right, *menus = frame.decode("ascii").splitlines()
    if header != "riverline-flop-capacity/1" or len(menus) != 3:
        raise ValueError("unexpected frame")
    ranges = []
    for side in (left, right):
        pairs = [entry.split(":") for entry in side.split(",")]
        weights = {k: float(v) for k, v in pairs}
        if len(weights) != len(pairs) or not all(x > 0 for x in weights.values()):
            raise ValueError("invalid range")
        ranges.append(weights)
    skip = len(board.split(",")) - 3
    if not 0 <= skip <= 2 or menus[:skip] != ["-"]*skip:
        raise ValueError("unexpected prior street")
    g = study_game(dict(format=DIRECT if skip else VERSION, board=board.split(","), ranges=ranges,
                        pot=int(pot), stack=int(stack), minBet=int(minimum),
                        streetMenus=dict(zip(game.STREETS[skip:], menus[skip:]))))
    return g, study_tree(g)


def witness(tree, path):
    digest = sha256()
    with path.open("rb") as fp:
        for i, n in enumerate(chain(tree.trunk, tree.group)):
            if n.kind == "d":
                fields = ["d", n.seat, n.amount, *(k for k, _ in n.edges)]
            elif n.kind == "f":
                fields = ["f", n.seat, int(2*n.amount)]
            elif n.kind == "c":
                fields = ["c", n.amount]
            else:
                fields = ["s", int(2*n.amount)]
            line = fp.readline(1024)
            if line != (" ".join(map(str, fields)) + "\n").encode():
                raise ValueError(f"public topology mismatch at template node {i}")
            digest.update(line)
        if fp.read(1):
            raise ValueError("trailing template nodes")
    return digest.hexdigest()


def metadata(g, tree, provenance):
    board = tuple(g.spec["board"])
    root = Node(board, (0., 0.))
    source = dict(provenance, backend="compact-cpu", algorithm="compact-dcfr/2",
                  prefix=[], absoluteReach=1., nodes=tree.nodes, sourceBoard=board,
                  contextId=rlp._digest({k: v for k, v in g.spec.items() if k != "board"}))
    source.pop("manifestSha256", None)
    source["manifestSha256"] = rlp._digest(source)
    identity = Game(root, g.pot / 100, g.hands, g.weights, source)
    return dict(gameId=identity.identity(), contextId=rlp._digest([source["contextId"], []]),
                provenance=source, currency="bb", spec=g.spec,
                game=dict(board=board, potBb=identity.pot, paidBb=root.paid,
                          hands=g.hands, weights=g.weights),
                scope="complete-tree", mode="fixed-policy", analysis="riverline-policy-evaluation/2",
                storage=blocks.FORMAT, strategyEncoding="raw-average-fp32",
                units=dict(amount="cbb", ev="display-bb", quality="centred-bb",
                           frequency="fraction", equity="fraction"),
                capabilities=["strategy", "eq", "ev", "actionEv", "reports"])


NATIVE_PINS = ("policySha256", "nativePolicySha256", "nativePolicyDescriptorSha256", "nativePolicy")


def _captured_native(fp, provenance, cancel):
    # A complete durable source receipt is still checked against exactly the
    # consumed raw and logical words. Avoid an additional full policy scan.
    if all(name in provenance for name in NATIVE_PINS):
        return fp.bind_expected(provenance)
    return fp.capture(cancel)


def _native_source(provenance):
    encoding = provenance.get("policySourceEncoding", "physical-average/2")
    if encoding not in ("physical-average/2", PACKED_FORMAT):
        raise ValueError("unknown CPU frozen policy source encoding")
    return encoding == PACKED_FORMAT


def bind_valued_source(provenance, pins, slots):
    """Seal actual consumed CPU source into the immutable archive manifest.

    Only call after the raw/packed producer has checked its consumed hashes
    and byte count. Legacy callers without a frozen receipt are unchanged.
    """
    frozen = provenance.get("frozenSource")
    if frozen is None:
        if "frozenSourceSha256" in provenance or "physicalPolicySha256" in provenance:
            raise ValueError("orphan frozen source binding")
        return {}
    from .frozen_source import bind_consumed_policy, canonical_sha
    from .cpu_frozen import quality as source_quality
    binding = bind_consumed_policy(frozen, pins["policySha256"], 4*slots)
    if (binding["frozenSourceSha256"] != provenance.get("frozenSourceSha256")
            or provenance.get("physicalPolicySha256", binding["physicalPolicySha256"]) != binding["physicalPolicySha256"]
            or frozen["backend"] != "cpu"
            or frozen["inputSha256"] != pins["inputSha256"]
            or frozen["topologySha256"] != pins["topologySha256"]
            or frozen["sourceCommit"] != provenance.get("sourceCommit")
            or frozen["buildSha256"] != provenance.get("candidateSha256")
            or frozen["rounds"] != provenance.get("rounds")
            or frozen["encoding"] != provenance.get("policySourceEncoding", "physical-average/2")
            or frozen["sourceQualitySha256"] != canonical_sha(source_quality(provenance))):
        raise ValueError("frozen source binding mismatch")
    return binding


@contextmanager
def source(frame, folder, provenance, *, audit=True, timings=None, validate_planes=True, defer_hash=False, cancel=None, source_stats=None):
    """Common (game, tree, identity, top, banks) producer, scoped to one frozen job."""
    tick = perf_counter()
    g, tree = geometry(frame)
    digest = witness(tree, folder / "topology.tsv")
    if len(g.board) == 3:
        tree.layouts(g.masks, g.cards)
    native = _native_source(provenance)
    slots = tree.turn_cells + tree.river_cells
    path = folder / (PACKED_DATA if native else "policy.f32")
    if timings is not None:
        timings["geometry_prepare_wall_s"] = perf_counter()-tick
    with (PackedPhysicalPolicy(folder, slots, provenance["bits"]) if native else path.open("rb")) as fp:
        initial = fstat(fp.fileno())
        if not native and initial.st_size != 4 * slots:
            raise ValueError("invalid policy length")
        _unchanged(path, initial, fp)
        # A previously authenticated source pin allows hashing the actual
        # consumed banks (including current turn/river and explicit audit).
        # A missing pin retains the original initial capture behavior.
        bound = "policySha256" in provenance
        if bound and (not isinstance(provenance["policySha256"], str)
                     or not re.fullmatch(r"[a-f0-9]{64}", provenance["policySha256"])):
            raise ValueError("invalid frozen source pin")
        defer_hash = not native and (bound or (defer_hash and not audit and len(g.board) == 3))
        pins = dict(inputSha256=sha256(frame).hexdigest(), topologySha256=digest)
        stream_hash = sha256() if defer_hash else None
        if not defer_hash:
            tick = perf_counter()
            if native:
                pins.update(_captured_native(fp, provenance, cancel))
            else:
                pins["policySha256"] = file_digest(fp, "sha256").hexdigest()
            if timings is not None:
                timings["spool_hash_wall_s"] = perf_counter()-tick
        elif bound:
            pins["policySha256"] = provenance["policySha256"]
        if any(provenance.get(key, val) != val for key, val in pins.items()):
            raise ValueError("frozen source identity mismatch")
        fp.seek(0)
        raw = _read(fp, tree.units[0]) if native else np.fromfile(fp, "<f4", count=tree.units[0])
        top = np.concatenate([raw[n.offset:n.offset+len(n.edges)*tree.widths[n.seat]]
                              for n in tree.trunk if n.kind == "d"])
        del raw
        meta = metadata(g, tree, dict(provenance, **pins))
        shapes = tuple(_shapes(tree))

        def banks():
            def read_policy(handle, count):
                raw = _read(handle, count)
                if stream_hash is not None:
                    tick = perf_counter()
                    stream_hash.update(raw)
                    if timings is not None:
                        timings["spool_hash_wall_s"] = timings.get("spool_hash_wall_s", 0.) + perf_counter()-tick
                return raw
            if len(g.board) != 3:
                from .remaining import evaluate_current
                producer = evaluate_current(fp, g, tree, read=read_policy)
            else:
                producer = evaluate(fp, g, tree, read=read_policy, timings=timings, cancel=cancel)
            for group, values, strategy, actions in producer:
                if validate_planes:
                    for data, shape in zip((values, strategy, actions), shapes[int(bool(group))]):
                        if data.shape != shape or not np.isfinite(data).all():
                            raise ValueError("invalid evaluation")
                    if group == 0 and not np.array_equal(top, strategy):
                        raise ValueError("root order mismatch")
                    del data
                yield group, values, strategy, actions
                del values, strategy, actions
            _unchanged(path, initial, fp)
            if stream_hash is not None:
                # The private producer hashes exactly the frozen bytes it used,
                # before the writer serializes its manifest / commits the file.
                if fp.tell() != initial.st_size or fp.read(1):
                    raise ValueError("unconsumed policy bytes")
                pins["policySha256"] = stream_hash.hexdigest()
                if provenance.get("policySha256", pins["policySha256"]) != pins["policySha256"]:
                    raise ValueError("frozen source identity mismatch")
            if native:
                fp.finish()
                if source_stats is not None:
                    source_stats.update(fp.stats)
            elif audit and stream_hash is None:
                fp.seek(0)
                if file_digest(fp, "sha256").hexdigest() != pins["policySha256"]:
                    raise ValueError("policy changed")
            _unchanged(path, initial, fp)
            binding = bind_valued_source(provenance, pins, slots)
            if stream_hash is not None or binding:
                final = metadata(g, tree, dict(provenance, **pins, **binding))
                if final["gameId"] != meta["gameId"]:
                    raise ValueError("frozen source game changed")
                meta.update(final)
        yield g, tree, meta, top, banks()


def _unchanged(path, initial, fp=None):
    def identity(info):
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns

    # Bind the pathname and the open handle to the initial private spool.
    if identity(initial) != identity(path.stat()) or (
            fp is not None and identity(initial) != identity(fstat(fp.fileno()))):
        raise ValueError("policy changed")


def save_full(frame, folder, output, provenance, *, budget, workers, cancel, progress, publishing,
              quality_response=True, validate=None):
    """Private native spool. Hash exactly the bytes consumed by the Full encoder."""
    from .archive import estimate
    from .capacity import FORMAT, publish
    from .parallel_full import _quality, _value_root, write_groups
    from .replay import Replay
    from .store import _check

    start = perf_counter()
    g, tree = geometry(frame)
    _check(len(g.board) == 3 and 1 <= workers <= 16, "invalid Full job")
    if not quality_response:
        from .frozen_source import validate_frozen_receipt, receipt_sha256
        source=validate_frozen_receipt(provenance.get("frozenSource"))
        from .frozen_source import canonical_sha
        from .cpu_frozen import quality as source_quality
        _check(source["backend"]=="cpu" and source["policySha256"]==provenance.get("policySha256")
               and receipt_sha256(source)==provenance.get("frozenSourceSha256")
               and source["rounds"]==provenance.get("rounds")
               and source["inputSha256"]==sha256(frame).hexdigest()
               and source["sourceCommit"]==provenance.get("sourceCommit")
               and source["buildSha256"]==provenance.get("candidateSha256")
               and source["sourceQualitySha256"]==canonical_sha(source_quality(provenance)),
               "value-only Full requires exact frozen source receipt")
    topology = witness(tree, folder / "topology.tsv")
    if not quality_response:
        _check(source["topologySha256"]==topology and source["publicNodes"]==tree.nodes
               and source["logicalPolicyBytes"]==4*(tree.turn_cells+tree.river_cells),
               "value-only Full frozen geometry mismatch")
    tree.layouts(g.masks, g.cards)
    native = _native_source(provenance)
    path = folder / (PACKED_DATA if native else "policy.f32")
    frozen = sha256()
    slots = tree.turn_cells + tree.river_cells
    native_stats = {}
    timings = dict(spool_read_wall_s=0., spool_sha256_wall_s=0.,
                   geometry_prepare_wall_s=perf_counter()-start)
    with publish(output, "full", estimate(tree, "full"), budget, cancel) as sink, (PackedPhysicalPolicy(folder, slots, provenance["bits"]) if native else path.open("rb")) as fp:
        initial = fstat(fp.fileno())
        _unchanged(path, initial, fp)
        captured = _captured_native(fp, provenance, cancel) if native else {}
        if any(provenance.get(key,val) != val for key,val in captured.items()):
            raise ValueError("frozen source identity mismatch")

        def read(count):
            tick = perf_counter()
            raw = _read(fp, count)
            timings["spool_read_wall_s"] += perf_counter()-tick
            tick = perf_counter()
            if not native:
                frozen.update(raw)
            timings["spool_sha256_wall_s"] += perf_counter()-tick
            return raw

        raw = read(tree.units[0])
        top = np.concatenate([raw[n.offset:n.offset+len(n.edges)*tree.widths[n.seat]]
                              for n in tree.trunk if n.kind == "d"])
        ev = Replay(g, tree, top)
        br = Replay(g, tree, top) if quality_response else None
        index, limit, _ = write_groups(sink, tree, ev, br, workers,
                                       lambda i: read(tree.infos[i-1][0]),
                                       lambda i: progress(i*49, 2402), timings=timings)
        _check(not fp.read(1), "trailing policy bytes")
        _unchanged(path, initial, fp)
        if native:
            fp.finish()
            native_stats.update(fp.stats)
        tick = perf_counter()
        if quality_response:
            front, quality = _quality(g, top, tree, ev, br)
            value_evidence={}
        else:
            front, value_ev = _value_root(g,top,tree,ev,cancel=cancel)
            quality=None
            value_evidence=dict(encodingValues={"method":"physical-fp64-values/1","evBb":value_ev},
                                qualityAudit="not-independently-audited")
        timings["root_quality_pack_wall_s"] = perf_counter()-tick
        tick = perf_counter()
        sink.write_block(front)
        index.append([0, 0, len(front), sha256(front).hexdigest()])
        timings["root_write_hash_wall_s"] = perf_counter()-tick
        _check(len(index) == 2402, "incomplete Full archive")
        progress(2402, 2402)
        pins = dict(provenance, inputSha256=sha256(frame).hexdigest(), topologySha256=topology,
                    policySha256=captured["policySha256"] if native else frozen.hexdigest())
        pins.update(captured)
        if any(provenance.get(name, pins[name]) != pins[name] for name in ("policySha256","inputSha256","topologySha256")):
            raise ValueError("frozen source identity mismatch")
        pins.update(bind_valued_source(provenance, pins, slots))
        meta = dict(metadata(g, tree, pins), storage=FORMAT, storageMode="full")
        errors = dict.fromkeys(("strategy", "normalization", "evBb", "eq", "actionEvBb"), 0.)
        manifest = sink.finish(dict(storageMode="full", meta=meta, layout="physical",
                                    blocks=index, maximumError=errors), timings=timings)
        size = sink.tell()
        if validate is not None:
            validate(sink.fp.name,manifest)
        sink.check()
        publishing()
        publish_started = perf_counter()
    timings["publication_wall_s"] = perf_counter()-publish_started
    return dict(manifestSha256=manifest, mode="full", gameId=meta["gameId"], nodes=tree.nodes,
                sourceManifestSha256=meta["provenance"]["manifestSha256"], handCounts=tree.widths,
                archiveBytes=size, totalBytes=size+budget.cache_bytes, checkpointBytes=budget.checkpoint_bytes,
                temporaryPeakBytes=size, maximumError=errors, seconds=perf_counter()-start,
                provenance=meta["provenance"], encodingQuality=quality, workers=limit,
                saveTimings=timings, **value_evidence, **({"nativeFreezeRead":native_stats} if native else {}))


def save_shared(frame, folder, output, provenance, *, mode, budget, cancel=None, progress=None,
                preview=False, validate=None, audit=True, workers=1, timings=None, activity=None, byte_audit=None):
    """Streaming S3 bridge. The common writer owns quotas, codec and atomic publication."""
    try:
        from .archive import SaveAbort, save_banks
        from .capacity import FORMAT
    except ImportError as exc:
        raise ValueError("shared writer unavailable") from exc
    if FORMAT != "riverline-study/3" or mode not in ("compact", "standard", "full"):
        raise ValueError("unsupported shared storage version or mode")
    timings = {} if timings is None else timings
    if activity is not None:
        activity(phase="prepare-frozen", group=None, completedGroups=0, totalGroups=None,
                 encoderWorkers=workers, elapsedSeconds=0., estimatedRemainingSeconds=None)
    abort = SaveAbort(cancel)
    source_stats = {}
    with source(frame, folder, provenance, audit=audit, timings=timings, validate_planes=False,
                defer_hash=mode in ("compact", "standard") and not preview, cancel=abort.cancel, source_stats=source_stats) as inputs:
        receipt = save_banks(output, *inputs, mode=mode, budget=budget, cancel=cancel,
                             progress=progress, preview=preview, validate=validate, audit=audit,
                             workers=workers, timings=timings, activity=activity, abort=abort,
                             owned_policy=len(inputs[0].board)==3 and not audit,
                             **({"byte_audit":byte_audit} if byte_audit is not None else {}))
        if not preview:
            receipt["provenance"] = inputs[2]["provenance"]
            if source_stats:
                receipt["nativeFreezeRead"] = source_stats
        return receipt


def save_reference(frame, folder, output, provenance, progress=lambda **k: None):
    """Write S2 to a private staging path. Verify every plane before publication."""
    start = perf_counter()
    hashes = {}
    timing = dict(evaluateSeconds=0., hashSeconds=0.)
    with source(frame, folder, provenance) as (g, tree, meta, top, banks):
        ready = perf_counter()

        def checked():
            while True:
                before = perf_counter()
                item = next(banks, None)
                if item is None:
                    return
                evaluated = perf_counter()
                timing["evaluateSeconds"] += evaluated - before
                hashes[item[0]] = [sha256(memoryview(x)).hexdigest() for x in item[1:]]
                timing["hashSeconds"] += perf_counter() - evaluated
                progress(stage="write", bank=item[0])
                yield item
                del item

        digest = blocks.write(output, meta, checked(), workers=4)
    written = perf_counter()
    floats = 0
    with open_study(output, digest) as db:
        root = db.summary([])
        error = max(abs(100 * v - g.pot / 2 - ref)
                    for v, ref in zip(root["ev"], provenance["evCbb"], strict=True))
        if error > .005:
            raise ValueError(f"root EV mismatch {error} cbb")
        for group in blocks.GROUPS:
            progress(stage="verify", bank=group)
            for name, expected in zip(blocks.SECTIONS, hashes[group], strict=True):
                count = db._blocks.size(group, name)
                floats += count
                h = sha256()
                for j in range(0, count, blocks.FLOATS):
                    h.update(db._blocks.read(group, name, j, min(count-j, blocks.FLOATS)))
                if h.hexdigest() != expected:
                    raise ValueError(f"plane mismatch {group} {name}")
    return dict(**timing, setupSeconds=ready-start, writtenSeconds=written-start,
                writeSeconds=written-ready-sum(timing.values()), verifySeconds=perf_counter()-written,
                manifestSha256=digest, archiveBytes=output.stat().st_size, gameId=meta["gameId"],
                provenance=meta["provenance"], verifiedFloats=floats, planeHashes=hashes,
                root=root, maxRootErrorCbb=error)
