"""S3 whole-tree producer from a pinned S2 or a pinned resident strategy."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import struct
from time import perf_counter

import numpy as np

from . import codec, rlp
from .capacity import Budget, FORMAT, publish
from .replay import Layout, Replay
from .store import _check, open_study
from .stream import _meta, _planes, _shapes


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


def _encode(layout, group, replay, mode, values, strategy, actions, errors, sink):
    rows, slots = layout.rows, layout.slots
    yield _front(strategy[slots[0]], values[rows[0]], actions[slots[0]])
    codes = []
    for river in range(1, 49):
        sink.check()
        ix = slots[river]
        raw = strategy[ix]
        if mode == "full":
            yield codec.pack(codec.shuffle(raw))
        else:
            data, err = codec.policy(replay, group, river, layout.nodes[rows[river]], raw,
                                     "compact-v2" if mode == "compact" else mode)
            errors[:2] = np.maximum(errors[:2], err)
            codes.append(data)
            strategy[ix] = raw
    approx, action = replay.run(layout, group, strategy)
    if mode == "full":
        _check(np.array_equal(approx, values) and np.array_equal(action, actions),
               "Full requires lossless FP32 replay")
        return
    steps = codec.STANDARD_CORRECTIONS if mode == "standard" else codec.LEGACY_CORRECTIONS
    for river, code in enumerate(codes, 1):
        sink.check()
        ix, act = rows[river], slots[river]
        residual = []
        planes = ((values[ix, 0], approx[ix, 0]),
                  (values[ix, 1], approx[ix, 1]),
                  (actions[act], action[act]))
        for j, ((ref, actual), params) in enumerate(zip(planes, steps, strict=True), 2):
            data, error = codec.corrections(ref, actual, *params)
            errors[j] = max(errors[j], error)
            residual.append(data)
        yield struct.pack("<I", len(code)) + code + codec.pack(b"".join(residual))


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
               audit=True):
    """Product handoff from an authenticated CPU or GPU bank provider."""
    begin = perf_counter()
    _check(meta["spec"] == game.spec and meta["provenance"]["nodes"] == tree.nodes,
           "wrong source geometry")
    _check(mode in ("compact", "standard", "full"), "unknown mode")
    expected = estimate(tree, mode)
    if preview:
        return budget.plan(output, mode, expected)
    with publish(output, mode, expected, budget, cancel) as sink:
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
        for group, values, policy, actions in banks:
            _check(type(group) is int and 0 <= group <= tree.groups and group not in seen,
                   "duplicate or invalid bank")
            seen.add(group)
            for plane, shape in zip((values, policy, actions), shapes[int(bool(group))]):
                _check(plane.dtype == "<f4" and plane.shape == shape and plane.flags.c_contiguous
                       and np.isfinite(plane).all(), "invalid bank")
            _check(not np.any(policy < 0), "negative strategy")
            del plane
            if group and direct:
                # A current-street CPU producer already obtained these planes
                # from the same physical policy in remaining.evaluate_current.
                if audit or verify_quality:
                    recovered, ev = replay.run(layout, group, policy)
                    _check(np.array_equal(recovered, values) and np.array_equal(ev, actions),
                           "invalid river bank")
                    del recovered, ev
                blocks = [codec.pack(codec.shuffle(policy))]
            elif group:
                if mode != "full":
                    policy = policy.copy()
                blocks = _encode(layout, group, replay, mode, values, policy, actions, errors, sink)
            else:
                _check(np.array_equal(top, policy), "initial strategy mismatch")
                trunk_values = values.copy()
                blocks = [_front(policy, values, actions)]
            for river, data in enumerate(blocks):
                if adaptive and river:
                    size, = struct.unpack_from("<I", data)
                    key = sha256(memoryview(data)[4:4+size]).digest()
                    if key in shared:
                        data = struct.pack("<IBB", 0, *shared[key]) + data[4+size:]
                    else:
                        shared[key] = group, river
                sink.write_block(data)
                index.append([group, river, len(data), sha256(data).hexdigest()])
            if group and response is not None:
                # _encode has installed the decoded strategy, including quantization.
                start = perf_counter()
                response.run(layout, group, policy, best=True)
                audit_seconds += perf_counter() - start
            if progress:
                progress(len(index), count)
            del values, policy, actions, blocks
        _check(len(index) == count and len(seen) == tree.groups+1, "incomplete S3")
        if not direct or audit or verify_quality:
            # Gate the actual stored policy as well as the lossless trunk display.
            trunk = Layout(tree, trunk=True)
            root, _ = replay.run(trunk, 0, top)
            if response is not None:
                from cuda.worker.game import joint as joint_mass
                start = perf_counter()
                response.run(trunk, 0, top, best=True)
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
        meta = dict(meta, storage=FORMAT, storageMode=mode, strategyEncoding=(
            "raw-average-fp32" if mode == "full" or direct else
            "river-positive-simplex/2" if adaptive else "river-positive-simplex/1"))
        stats = dict(zip(("strategy", "normalization", "evBb", "eq", "actionEvBb"), errors.tolist()))
        layout_name = "current-1" if direct else {
            "full": "physical", "compact": "physical-2", "standard": "physical-3"
        }[mode]
        manifest = sink.finish(dict(storageMode=mode, meta=meta, layout=layout_name,
                                    blocks=index, maximumError=stats))
        size = sink.tell()
        if audit:
            from .physical import Physical
            with Physical(sink.fp.name, manifest) as db:
                db.verify(sink.check)
        if validate:
            validate(sink.fp.name, manifest)
        sink.check()
    return dict(manifestSha256=manifest, mode=mode, gameId=meta["gameId"], nodes=tree.nodes,
                sourceManifestSha256=meta["provenance"].get("manifestSha256"),
                handCounts=tree.widths, archiveBytes=size, totalBytes=size+budget.cache_bytes,
                checkpointBytes=budget.checkpoint_bytes, temporaryPeakBytes=size,
                maximumError=stats, seconds=perf_counter()-begin, **extra)
