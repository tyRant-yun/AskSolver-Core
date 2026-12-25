"""S3 whole-tree producer from a pinned S2 or a pinned resident strategy."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import struct
from time import perf_counter
from threading import Event, Lock

import numpy as np

from . import codec, rlp
from .capacity import Budget, FORMAT, publish
from .replay import Layout, Replay
from .store import _check, open_study
from .stream import _meta, _planes, _shapes


class SaveAbort:
    """One save pipeline's external cancellation and original internal failure."""
    def __init__(self, cancel=None):
        self.external = cancel
        self.event = Event()
        self.lock = Lock()
        self.first = None

    def cancel(self):
        return self.event.is_set() or (self.external is not None and self.external())

    def fail(self, exc):
        # Publish the cause before opening the cooperative cancellation fence.
        # An interrupted sibling must never replace the original failure.
        with self.lock:
            if self.first is None:
                self.first = exc
                self.event.set()
            return self.first


@contextmanager
def _encoding_pool(workers, abort, pending, timings):
    pool = ThreadPoolExecutor(workers) if workers > 1 else None
    try:
        yield pool
    except BaseException as exc:
        cause = abort.fail(exc)
        for _, future in pending:
            future.cancel()
        if hasattr(cause, "save_task_timings"):
            if not isinstance(cause, InterruptedError):
                timings["failed_task_count"] += 1
            for key, value in cause.save_task_timings.items():
                timings[key] = timings.get(key, 0.) + value
        # Signal running tasks before joining the executor, even while the
        # ordered writer itself encounters an I/O or validation error.
        if cause is exc:
            raise
        raise cause from None
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=abort.event.is_set())


def estimate(tree, mode):
    # Calibrated on physical (non-blocked) action cells. Advisory only.
    cells = tree.turn_cells + tree.river_cells
    if tree.groups in (0, 48):
        # Current layouts are identical in all modes. Estimate the lossless
        # front plus shuffled river policies, with no on-disk value planes.
        front = 8 * (tree.units[0] + tree.ntrunk * sum(tree.widths))
        return (1 << 15) + front // 2 + int(1.25 * tree.river_cells)
    return (1 << 19) + int(cells * {"compact": 1.04, "standard": 1.65, "full": 3.3}[mode])


def _front(strategy, values, actions):
    return codec.pack(b"".join(codec.shuffle(x) for x in (strategy, values, actions)))


def _span(timings, name, tick):
    if timings is not None:
        timings[name] = timings.get(name, 0.) + perf_counter()-tick


def _encode(layout, group, replay, mode, values, strategy, actions, errors, sink, timings=None, activity=None):
    sink.check()
    rows, slots = layout.rows, layout.slots
    tick = perf_counter()
    front = _front(strategy[slots[0]], values[rows[0]], actions[slots[0]])
    _span(timings, "front_pack_task_s", tick)
    yield front
    codes = []
    if activity:
        activity("quantize-policy" if mode != "full" else "compress-policy")
    for river in range(1, 49):
        sink.check()
        ix = slots[river]
        raw = strategy[ix]
        tick = perf_counter()
        if mode == "full":
            frame = codec.pack(codec.shuffle(raw))
            _span(timings, "river_compress_task_s", tick)
            yield frame
        else:
            data, err = codec.policy(replay, group, river, layout.nodes[rows[river]], raw,
                                     "compact-v2" if mode == "compact" else mode)
            errors[:2] = np.maximum(errors[:2], err)
            codes.append(data)
            strategy[ix] = raw
            _span(timings, "river_policy_codec_task_s", tick)
    if activity:
        activity("replay-quantized")
    tick = perf_counter()
    approx, action = replay.run(layout, group, strategy, projection="all" if mode == "full" else "rivers", cancel=sink.cancel)
    _span(timings, "decoded_replay_task_s", tick)
    if mode == "full":
        _check(np.array_equal(approx, values) and np.array_equal(action, actions),
               "Full requires lossless FP32 replay")
        return
    steps = codec.STANDARD_CORRECTIONS if mode == "standard" else codec.LEGACY_CORRECTIONS
    if activity:
        activity("encode-residual")
    for river, code in enumerate(codes, 1):
        sink.check()
        ix, act = rows[river], slots[river]
        tick = perf_counter()
        residual = []
        planes = ((values[ix, 0], approx[ix, 0]),
                  (values[ix, 1], approx[ix, 1]),
                  (actions[act], action[act]))
        for j, ((ref, actual), params) in enumerate(zip(planes, steps, strict=True), 2):
            data, error = codec.corrections(ref, actual, *params)
            errors[j] = max(errors[j], error)
            residual.append(data)
        _span(timings, "river_residual_task_s", tick)
        tick = perf_counter()
        packet = struct.pack("<I", len(code)) + code + codec.pack(b"".join(residual))
        _span(timings, "river_compress_task_s", tick)
        yield packet


def _from_s2(db):
    def bank(group):
        for name in ("values", "strategies", "action_ev"):
            count = db._blocks.size(group, name)
            raw = np.frombuffer(db._blocks.read(group, name, 0, count), dtype="=f4")
            _check(np.isfinite(raw).all() and (name != "strategies" or np.all(raw >= 0)),
                   "invalid S2 data")
            yield raw.reshape(-1, 2, db._width) if name == "values" else raw
    for group in (*range(1, 50), 0):
        yield group, *bank(group)


def _inputs(fp, game, tree, meta, identity, reader):
    # Flop policy is needed before the evaluated trunk arrives last.
    fp.seek(0)
    raw = np.fromfile(fp, "<f4", count=tree.units[0])
    top = np.empty_like(raw)
    offset = 0
    for n in tree.trunk:
        if n.kind == "d":
            width = len(n.edges)*tree.widths[n.seat]
            top[offset:offset+width] = raw[n.offset:n.offset+width]
            offset += width
    return (game, tree, meta, top,
           _planes(fp, game, tree, identity, reader, tuple(_shapes(tree)), None))


@contextmanager
def source(path, digest, algorithm=None):
    """Yield identity, geometry and a lazy stream. No solves or staging S2."""
    _check(isinstance(digest, str) and len(digest) == 64, "trusted source receipt required")
    from .average import FrozenAverage
    if isinstance(path, FrozenAverage):
        with path.open(digest) as inputs:
            yield inputs
    elif Path(path).suffix.lower() == ".rlp":
        reader = rlp._reader(algorithm)
        with reader.open_session_archive(Path(path)) as fp:
            identity = reader.file_identity(fp)
            game, tree, summary = reader.metadata(fp, digest)
            _check(algorithm is None or algorithm == summary["algorithm"], "unexpected algorithm")
            yield _inputs(fp, game, tree, _meta(game, tree, summary), identity, reader)
    else:
        from .stream_reader import StreamStudy
        with open_study(path, digest) as db:
            _check(type(db) is StreamStudy, "expected S2 or resident policy")
            yield (db._game, db._tree, db.meta,
                   np.array(db._blocks.read(0, "strategies", 0, db._tree.units[0])), _from_s2(db))


def save_tree(path, digest, output, *, mode="standard", budget=Budget(),
              algorithm=None, progress=None, cancel=None, preview=False, verify_quality=False,
              fast_full=False, workers=4):
    if fast_full and mode != "full":
        raise ValueError("--fast-full requires --storage full")
    if fast_full and not preview:
        from .parallel_full import save

        def done(group):
            progress(group*49 if group else 2402, 2402)

        return save(path, digest, output, workers=workers, algorithm=algorithm, budget=budget,
                    progress=done if progress else None, cancel=cancel)
    begin = perf_counter()
    with source(path, digest, algorithm) as inputs:
        result = save_banks(output, *inputs, mode=mode, budget=budget, progress=progress,
                            cancel=cancel, preview=preview, verify_quality=verify_quality)
    if not preview:
        result["seconds"] = perf_counter()-begin
    return result


def save_banks(output, game, tree, meta, top, banks, *, mode="standard", budget=Budget(),
               progress=None, cancel=None, preview=False, validate=None, verify_quality=False,
               audit=True, workers=1, timings=None, activity=None, abort=None, byte_audit=None,
               owned_policy=False):
    """Product handoff from an authenticated CPU or GPU bank provider."""
    begin = perf_counter()
    _check(meta["spec"] == game.spec and meta["provenance"]["nodes"] == tree.nodes,
           "wrong source geometry")
    _check(mode in ("compact", "standard", "full"), "unknown mode")
    _check(byte_audit is None or type(byte_audit) is bool, "invalid byte audit intent")
    scan_bytes = audit if byte_audit is None else byte_audit
    expected = estimate(tree, mode)
    if preview:
        return budget.plan(output, mode, expected)
    timings = {} if timings is None else timings
    _check(type(workers) is int and 1 <= workers <= 8, "invalid encoder workers")
    # Only the authenticated non-audit flop producer opts into this queue.
    # Current street, Full, external audit and quality keep their prior path.
    worker_count = workers if not audit and not verify_quality and mode != "full" and len(game.board) == 3 else 1
    _check(type(owned_policy) is bool, "invalid policy ownership")
    # Only a producer explicitly transferring a unique dense bank may opt in.
    # Never mutate a shared/imported or audited strategy input.
    borrow_policy = owned_policy and not audit and not verify_quality and mode in ("standard", "compact") and len(game.board) == 3
    timings["encoder_workers"] = worker_count
    timings["owned_policy_banks"] = 0
    timings["policy_copy_bytes"] = 0
    timings["policy_copy_wall_s"] = 0.
    timings["archive_packet_bytes"] = 0
    timings["bank_groups_completed"] = 0
    timings["bank_groups_started"] = 0
    timings["failed_task_count"] = 0
    timings["maximum_pending_banks"] = 0
    timings["source_wait_wall_s"] = 0.
    timings["bank_wait_wall_s"] = 0.
    timings["bank_validate_wall_s"] = 0.
    timings["block_index_hash_wall_s"] = 0.
    timings["file_write_wall_s"] = 0.
    timings["group_reduce_wall_s"] = 0.
    abort = SaveAbort(cancel) if abort is None else abort
    with publish(output, mode, expected, budget, abort.cancel) as sink:
        direct = len(game.board) > 3
        layout = Layout(tree) if tree.groups else None
        count = 1 + (tree.groups if direct else 49*49)
        replay = Replay(game, tree, top)
        response = Replay(game, tree, top) if verify_quality else None
        audit_seconds = 0.
        extra = {}
        errors = np.zeros(5)
        index = []
        shared = {}
        adaptive = mode == "compact" and not direct
        seen = set()
        shapes = tuple(_shapes(tree))
        pipeline_started = perf_counter()
        def announce(phase, group=None):
            if activity is not None:
                done = timings["bank_groups_completed"]
                elapsed = perf_counter()-pipeline_started
                estimate = (tree.groups+1-done)*elapsed/done if done >= 3 else None
                activity(phase=phase, group=group, completedGroups=done,
                         totalGroups=tree.groups+1, encoderWorkers=worker_count,
                         elapsedSeconds=elapsed, estimatedRemainingSeconds=estimate)

        def write(group, frames):
            # Single ordered writer owns physical order, Compact code dedup
            # and the file lease. Worker threads only build private packets.
            for river, data in enumerate(frames):
                if not river:
                    announce("write-bank", group)
                tick = perf_counter()
                if adaptive and river:
                    size, = struct.unpack_from("<I", data)
                    key = sha256(memoryview(data)[4:4+size]).digest()
                    if key in shared:
                        data = struct.pack("<IBB", 0, *shared[key]) + data[4+size:]
                    else:
                        shared[key] = group, river
                digest = sha256(data).hexdigest()
                _span(timings, "block_index_hash_wall_s", tick)
                tick = perf_counter()
                sink.write_block(data)
                timings["archive_packet_bytes"] += len(data)
                _span(timings, "file_write_wall_s", tick)
                index.append([group, river, len(data), digest])
            timings["bank_groups_completed"] += 1
            if progress:
                progress(len(index), count)

        def take_policy(policy):
            if borrow_policy and policy.flags.owndata and policy.flags.writeable and policy.flags.c_contiguous:
                timings["owned_policy_banks"] += 1
                return policy
            tick = perf_counter()
            copy = policy.copy()
            timings["policy_copy_bytes"] += policy.nbytes
            _span(timings, "policy_copy_wall_s", tick)
            return copy

        def build_group(group, values, policy, actions):
            spent = {}
            try:
                sink.check()
                local = replay.fork()
                err = np.zeros(5)
                frames = list(_encode(layout, group, local, mode, values, policy, actions,
                                      err, sink, spent))
                sink.check()
                return frames, local.sums, err, spent
            except BaseException as exc:
                exc.save_task_timings = spent
                abort.fail(exc)
                raise

        pending = deque()
        def consume():
            group, future = pending.popleft()
            announce("wait-encode", group)
            tick = perf_counter()
            try:
                frames, sums, err, spent = future.result()
            finally:
                _span(timings, "bank_wait_wall_s", tick)
            tick = perf_counter()
            # IEEE-754 addition order matches the serial deck-order producer.
            replay.sums += sums
            errors[:] = np.maximum(errors, err)
            for key, value in spent.items():
                timings[key] = timings.get(key, 0.) + value
            _span(timings, "group_reduce_wall_s", tick)
            write(group, frames)

        with _encoding_pool(worker_count, abort, pending, timings) as pool:
            bank_stream = iter(banks)
            while True:
                sink.check()
                announce("evaluate-bank")
                tick = perf_counter()
                bank = next(bank_stream, None)
                _span(timings, "source_wait_wall_s", tick)
                if bank is None:
                    break
                group, values, policy, actions = bank
                del bank
                tick = perf_counter()
                _check(type(group) is int and 0 <= group <= tree.groups and group not in seen,
                       "duplicate or invalid bank")
                seen.add(group)
                timings["bank_groups_started"] += 1
                for plane, shape in zip((values, policy, actions), shapes[int(bool(group))]):
                    _check(plane.dtype == "<f4" and plane.shape == shape and plane.flags.c_contiguous
                           and np.isfinite(plane).all(), "invalid bank")
                _check(not np.any(policy < 0), "negative strategy")
                del plane
                _span(timings, "bank_validate_wall_s", tick)
                if pool is not None and group:
                    announce("encode-bank", group)
                    pending.append((group, pool.submit(build_group, group, values, take_policy(policy), actions)))
                    timings["maximum_pending_banks"] = max(timings["maximum_pending_banks"], len(pending))
                    del values, policy, actions
                    if len(pending) == worker_count:
                        consume()
                    continue
                while pending:
                    consume()
                if group and direct:
                    announce("encode-bank", group)
                    # Current-street producer obtained displays from this same policy.
                    if audit or verify_quality:
                        recovered, ev = replay.run(layout, group, policy)
                        _check(np.array_equal(recovered, values) and np.array_equal(ev, actions),
                               "invalid river bank")
                        del recovered, ev
                    tick = perf_counter()
                    frames = [codec.pack(codec.shuffle(policy))]
                    _span(timings, "river_compress_task_s", tick)
                elif group:
                    announce("encode-bank", group)
                    if mode != "full":
                        policy = take_policy(policy)
                    frames = _encode(layout, group, replay, mode, values, policy, actions, errors, sink, timings,
                                     lambda phase: announce(phase, group))
                else:
                    _check(np.array_equal(top, policy), "initial strategy mismatch")
                    trunk_values = values.copy()
                    tick = perf_counter()
                    frames = [_front(policy, values, actions)]
                    _span(timings, "front_pack_task_s", tick)
                write(group, frames)
                if group and response is not None:
                    # _encode installed the decoded strategy, including quantization.
                    start = perf_counter()
                    response.run(layout, group, policy, best=True, projection="summary")
                    audit_seconds += perf_counter() - start
                del values, policy, actions, frames
            while pending:
                consume()
        _check(len(index) == count and len(seen) == tree.groups+1, "incomplete S3")
        announce("root-check")
        tick = perf_counter()
        if not direct or audit or verify_quality:
            # Gate the actual stored policy as well as the lossless trunk display.
            trunk = Layout(tree, trunk=True)
            root, _ = replay.run(trunk, 0, top, projection="all" if direct else "summary", cancel=sink.cancel)
            if response is not None:
                from cuda.worker.game import joint as joint_mass
                start = perf_counter()
                response.run(trunk, 0, top, best=True, projection="summary")
                mass = joint_mass(game.masks, game.weights)
                def scores(run):
                    return [float(np.dot(weights, row) / mass / 100)
                            for weights, row in zip(game.weights, np.split(run.root, [game.widths[0]]))]
                ev, br = scores(replay), scores(response)
                gap = sum(br) - sum(ev)
                _check(abs(sum(ev)) < 1e-7 and all(b >= v - 1e-7 for b, v in zip(br, ev)),
                       "invalid physical FP64 replay")
                extra["quality"] = dict(method="physical-fp64/1", evBb=ev, brBb=br,
                                        nashConvBb=gap, halfPct=gap * 5000 / game.pot,
                                        brSeconds=audit_seconds + perf_counter() - start)
            if direct:
                _check(np.array_equal(root, trunk_values), "incorrect current street values")
            from cuda.worker.game import compatible
            at = 0
            for seat, weights in enumerate(game.weights):
                opp = compatible(game.masks[seat], game.masks[1-seat], game.weights[1-seat])
                joint = np.asarray(opp)*weights
                diff = (root[0, 0, at:at+len(weights)].astype(float) -
                        trunk_values[0, 0, at:at+len(weights)])
                _check(abs(np.dot(joint, diff)) <= .0001*joint.sum(), "root EV exceeds limit")
                at += len(weights)
        _span(timings, "root_check_wall_s", tick)
        meta = dict(meta, storage=FORMAT, storageMode=mode, strategyEncoding=(
            "raw-average-fp32" if mode == "full" or direct else
            "river-positive-simplex/2" if adaptive else "river-positive-simplex/1"))
        if meta["provenance"].get("backend") == "compact-cpu":
            pin = meta["provenance"].get("policySha256", "")
            _check(isinstance(pin, str) and len(pin) == 64 and all(c in "0123456789abcdef" for c in pin),
                   "missing CPU source policy pin")
        stats = dict(zip(("strategy", "normalization", "evBb", "eq", "actionEvBb"), errors.tolist()))
        layout_name = "current-1" if direct else {
            "full": "physical", "compact": "physical-2", "standard": "physical-3"
        }[mode]
        announce("flush-manifest")
        manifest = sink.finish(dict(storageMode=mode, meta=meta, layout=layout_name,
                                    blocks=index, maximumError=stats), timings=timings)
        size = sink.tell()
        tick = perf_counter()
        if scan_bytes:
            from .physical import Physical
            with Physical(sink.fp.name, manifest) as db:
                db.verify(sink.check)
        if validate:
            validate(sink.fp.name, manifest)
        _span(timings, "optional_verify_wall_s", tick)
        sink.check()
        tick = perf_counter()
    _span(timings, "publication_wall_s", tick)
    return dict(manifestSha256=manifest, mode=mode, gameId=meta["gameId"], nodes=tree.nodes,
                sourceManifestSha256=meta["provenance"].get("manifestSha256"),
                handCounts=tree.widths, archiveBytes=size, totalBytes=size+budget.cache_bytes,
                checkpointBytes=budget.checkpoint_bytes, temporaryPeakBytes=size,
                maximumError=stats, seconds=perf_counter()-begin, saveTimings=timings, **extra)
