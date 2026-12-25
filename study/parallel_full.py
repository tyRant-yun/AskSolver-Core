"""Bounded parallel S3 Full production from an authenticated physical RLP."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from ctypes import c_int, c_void_p
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from . import codec, rlp
from .archive import _front, estimate
from .capacity import Budget, FORMAT, MIB, publish
from .physical import Physical
from .replay import Layout, Replay
from .store import _check
from .stream import _meta
from .stream_eval import _library, _template, _cancel_callback


def _authenticate(array, digest):
    _check(sha256(array).hexdigest() == digest, "bank checksum mismatch")
    if array.size:
        _check(np.isfinite(array).all() and array.min() >= 0, "invalid policy")


def _read(fp, count):
    data = np.fromfile(fp, "<f4", count)
    _check(len(data) == count, "short policy bank")
    return data


def _pack_river(plane, *, direct):
    # Keep the original CPU and direct GPU packing inputs and levels.
    return codec.pack(plane if direct else plane.tobytes(),
                      level=1 if direct else 5)


class Encoder:
    """Immutable geometry shared by tasks. No node-by-hand river EV planes."""
    def __init__(self, tree, replay):
        self.replay = replay
        self.nodes, self.edges = _template(tree, False)
        self.starts = np.array([tree.trunk[i].edges[0][1]-tree.ntrunk for i, _, _ in tree.frontier],
                               dtype="<i4")
        # Consecutive policy rows per board, preserving template order.
        counts = np.zeros(49, dtype=np.int64)
        turn = 0
        for row in self.nodes:
            board = row[2]
            if board == 0:
                row[6] = turn
                turn += 1
            if row[0] == ord("d"):
                row[7] = counts[board]
                counts[board] += int(row[5])*tree.widths[row[1]]
        self.turn = turn
        self.ends = np.cumsum(counts)
        self.length = int(self.ends[-1])
        _check(self.length == tree.units[1], "inconsistent policy length")
        self.nodes[:, 7] += (self.ends-counts)[self.nodes[:, 2]].astype("<i4")
        self.run = _library().full_bank
        self.run.argtypes = [c_int]*8 + [c_void_p]*11
        self.run.restype = c_int

    def encode(self, group, raw, digest):
        _authenticate(raw, digest)
        return self.evaluate(group, raw)

    def evaluate(self, group, raw, *, direct=False, timings=None, quality_response=True, cancel=None):
        # Each profiled task owns its own dict. The consumer combines times
        # after future.result(); these worker-wall spans can overlap.
        start = perf_counter() if timings is not None else None
        r = self.replay
        turn = r.game.cards[group-1]
        dead = r.flop | (1 << turn)
        cards = np.array([dead]+[dead | (1 << x) for x in r.game.cards if x != turn], "<u8")
        sums = np.empty((2 if quality_response else 1, *r.weights.shape), "<f8")
        policy = raw if direct else np.empty(self.length, "<f4")
        front = int(self.ends[0])
        values = np.empty((self.turn, 2, len(r.hands)), "<f4")
        actions = np.empty(front, "<f4")
        arrays = (self.nodes, self.edges, self.starts, r.hands, cards, r.weights,
                  raw, sums, values, policy, actions)
        if timings is not None:
            timings["group_setup_task_s"] = perf_counter()-start
            start = perf_counter()
        args=(*r.game.widths, len(self.nodes), len(self.starts), len(raw),
              self.length, front, self.turn, *(a.ctypes.data for a in arrays))
        if quality_response:
            status=self.run(*args)
        else:
            interrupt=_cancel_callback(cancel)
            run=_library().full_policy_bank if interrupt is None else _library().full_policy_cancel_bank
            run.argtypes=[c_int]*8+[c_void_p]*11+([type(interrupt)] if interrupt is not None else [])
            run.restype=c_int
            status=run(*args,*([interrupt] if interrupt is not None else []))
        if status==2:
            raise InterruptedError("Full value generation cancelled")
        if timings is not None:
            timings["group_native_eval_task_s"] = perf_counter()-start
            start = perf_counter()
        _check(status == 0 and all(np.isfinite(x).all() for x in (sums, values, actions)),
               "invalid Full evaluation")
        if timings is not None:
            timings["group_finite_check_task_s"] = perf_counter()-start
            start = perf_counter()
        frames = [_front(policy[:front], values, actions)]
        if timings is not None:
            timings["group_front_pack_task_s"] = perf_counter()-start
            timings["group_shuffle_task_s"] = timings["group_river_pack_task_s"] = 0.
        for start, end in zip(self.ends[:-1], self.ends[1:], strict=True):
            # Copy once in C order. ndarray.tobytes on a strided transpose
            # otherwise executes the slower general iterator.
            tick = perf_counter() if timings is not None else None
            plane = policy[start:end].view("u1").reshape(-1, 4).T.copy()
            if timings is not None:
                timings["group_shuffle_task_s"] += perf_counter()-tick
                tick = perf_counter()
            frames.append(_pack_river(plane, direct=direct))
            if timings is not None:
                timings["group_river_pack_task_s"] += perf_counter()-tick
        tick = perf_counter() if timings is not None else None
        result = [(data, sha256(data).hexdigest()) for data in frames]
        if timings is not None:
            timings["group_hash_task_s"] = perf_counter()-tick
        return sums, result


def _value_root(game,top,tree,ev,*,cancel=None):
    from cuda.worker.game import joint
    values,actions=ev.run(Layout(tree,trunk=True),0,top,cancel=cancel)
    mass=joint(game.masks,game.weights)
    v=[float(np.dot(w,row)/mass/100) for w,row in
       zip(game.weights,np.split(ev.root,[game.widths[0]]),strict=True)]
    _check(np.isfinite(values).all() and np.isfinite(actions).all() and abs(sum(v))<1e-7,
           "invalid physical FP64 values")
    return _front(top,values,actions),v


def _quality(game, top, tree, ev, br):
    from cuda.worker.game import joint
    layout = Layout(tree, trunk=True)
    values, actions = ev.run(layout, 0, top)
    br.run(layout, 0, top, best=True)
    mass = joint(game.masks, game.weights)
    def scores(run):
        return [float(np.dot(w, row)/mass/100) for w, row in
                zip(game.weights, np.split(run.root, [game.widths[0]]), strict=True)]
    v, b = scores(ev), scores(br)
    gap = sum(b)-sum(v)
    _check(np.isfinite(values).all() and np.isfinite(actions).all() and abs(sum(v)) < 1e-7
           and all(y >= x-1e-7 for x, y in zip(v, b)), "invalid physical FP64 replay")
    return _front(top, values, actions), dict(method="physical-fp64/1", evBb=v, brBb=b,
                                            nashConvBb=gap, halfPct=gap*5000/game.pot)


def write_groups(sink, t, ev, br, workers, load, progress, *, hashes=None, timings=None):
    """Bound outstanding banks and commit physical turns in deck order."""
    _check(timings is None or hashes is None, "timings require the CPU spool")
    start = perf_counter() if timings is not None else None
    encoder = Encoder(t, ev)
    if timings is not None:
        timings["group_encoder_prepare_wall_s"] = perf_counter()-start
        for key in ("group_wait_wall_s", "group_reduce_wall_s", "group_write_wall_s"):
            timings[key] = 0.
    # Bound concurrent raw, dense, compressed and scratch buffers.
    per_task = 4*(max(n for n, *_ in t.infos)+2*encoder.length) + 64*MIB
    limit = min(workers, max(1, 3584*MIB // per_task))
    index, pending = [], deque()
    def consume():
        group, future, task = pending.popleft()
        tick = perf_counter() if timings is not None else None
        sums, frames = future.result()
        if timings is not None:
            timings["group_wait_wall_s"] += perf_counter()-tick
            for key, value in task.items():
                timings[key] = timings.get(key, 0.)+value
            tick = perf_counter()
        ev.sums += sums[0]
        if br is not None:
            br.sums += sums[1]
        if timings is not None:
            timings["group_reduce_wall_s"] += perf_counter()-tick
            tick = perf_counter()
        for river, (data, fingerprint) in enumerate(frames):
            sink.write_block(data)
            index.append([group, river, len(data), fingerprint])
        if timings is not None:
            timings["group_write_wall_s"] += perf_counter()-tick
        if progress:
            progress(group)
    prepared = perf_counter()
    with ThreadPoolExecutor(limit) as pool:
        for group in range(1, 50):
            sink.check()
            data = load(group)
            task = {} if timings is not None else None
            if br is None:
                _check(hashes is None,"value-only Full requires an authenticated consuming source")
                future=pool.submit(encoder.evaluate,group,data,timings=task,quality_response=False,
                                   cancel=getattr(sink,"cancel",None))
            elif timings is not None:
                future = pool.submit(encoder.evaluate, group, data, timings=task)
            elif hashes is None:
                future = pool.submit(encoder.evaluate, group, data)
            else:
                future = pool.submit(encoder.encode, group, data, hashes[group])
            pending.append((group, future, task))
            del future
            del data
            if len(pending) == limit:
                consume()
        while pending:
            consume()
    if timings is not None:
        timings["group_pipeline_wall_s"] = perf_counter()-prepared
    return index, limit, prepared


def save(source, digest, output, *, workers, algorithm=None, progress=None, budget=Budget(),
         cancel=None):
    """Preserve S3 Full wire bytes. Always evaluate physical FP64 quality."""
    begin = perf_counter()
    source, output = Path(source), Path(output)
    _check(source.suffix.lower() == ".rlp" and isinstance(digest, str) and len(digest) == 64,
           "pinned physical RLP required")
    _check(type(workers) is int and 1 <= workers <= 16, "invalid worker count")
    reader = rlp._reader(algorithm)
    with reader.open_session_archive(source) as fp:
        identity = reader.file_identity(fp)
        # Authenticate each bank inside its task instead of scanning a
        # multi-GiB source twice. No partially verified study is published.
        g, t, summary, hashes = reader._manifest(fp, digest)
        _check(algorithm is None or summary["algorithm"] == algorithm, "unexpected algorithm")
        meta = dict(_meta(g, t, summary), storage=FORMAT, storageMode="full")
        sizes = reader.bank_sizes(t)
        raw = _read(fp, sizes[0])
        _authenticate(raw, hashes[0])
        top = np.empty_like(raw)
        offset = 0
        for n in t.trunk:
            if n.kind == "d":
                length = len(n.edges)*g.widths[n.seat]
                top[offset:offset+length] = raw[n.offset:n.offset+length]
                offset += length
        ev, br = Replay(g, t, top), Replay(g, t, top)
        expected = estimate(t, "full")
        with publish(output, "full", expected, budget, cancel) as sink:
            def load(group):
                return _read(fp, sizes[group])

            index, limit, prepared = write_groups(sink, t, ev, br, workers, load, progress, hashes=hashes)
            _check(reader.file_identity(fp) == identity, "archive changed during evaluation")
            data, quality = _quality(g, top, t, ev, br)
            sink.write_block(data)
            index.append([0, 0, len(data), sha256(data).hexdigest()])
            if progress:
                progress(0)
            errors = dict.fromkeys(("strategy", "normalization", "evBb", "eq", "actionEvBb"), 0.)
            manifest = sink.finish(dict(storageMode="full", meta=meta, layout="physical",
                                        blocks=index, maximumError=errors))
            size = sink.tell()
            written = perf_counter()
            with Physical(sink.fp.name, manifest) as study:
                study.verify(sink.check)
            sink.check()
    end = perf_counter()
    return dict(manifestSha256=manifest, mode="full", gameId=meta["gameId"], nodes=t.nodes,
                sourceManifestSha256=digest, handCounts=t.widths, archiveBytes=size,
                totalBytes=size+budget.cache_bytes, checkpointBytes=budget.checkpoint_bytes,
                temporaryPeakBytes=size, maximumError=errors, seconds=end-begin, quality=quality,
                pipeline="parallel-full/1", workers=limit, prepareSeconds=prepared-begin,
                evaluateAndWriteSeconds=written-prepared, verifySeconds=end-written)
