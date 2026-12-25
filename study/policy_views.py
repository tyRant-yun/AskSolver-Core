"""Fixed saved-policy evaluation, separated from fast strategy/reach queries.

No training, no best-response update, no silent approximate or zero values.
Proof-stage evaluator: bounded flop-bank streaming and turn/river-local subtree.
"""
from collections import OrderedDict
from ctypes import c_int, c_void_p
from dataclasses import dataclass
from hashlib import sha256, file_digest
from pathlib import Path
import os
from threading import RLock

import numpy as np

from . import reports
from .replay import Layout, Replay
from .stream_eval import _library
from .stream_reader import _opponents

MIB = 1 << 20
MAX_WORK_BYTES = 128*MIB
MAX_VISIT_CELLS = 20_000_000
MAX_CACHE_BYTES = 8*MIB
PROFILE = "fixed-policy-lazy/1"
EVALUATOR = "fixed-subtree-native/1"


def _cancel(cancel):
    if cancel and cancel():
        raise InterruptedError("fixed-policy evaluation cancelled")


def _admit(nodes, units, width, board_count, visits=1, limit=MAX_WORK_BYTES):
    # Conservative incremental estimated workspace, not an OS-enforced cap.
    # Dense policy, native scratch, materialized values, board rank rows and
    # Python + native descriptor overhead. Reject before allocation.
    estimated = nodes * (256 + 8 * width) + 20 * units + 128 * board_count * width + 16*MIB
    if (estimated > limit or (nodes * width + units) * visits > MAX_VISIT_CELLS):
        raise ValueError("fixed-policy evaluation exceeds prototype resource budget")
    return estimated


def _node_strategy(db, group, i):
    n = db._node(i)
    count = len(n.edges) * db._game.widths[n.seat]
    return np.asarray(db._read(group, "strategies", db._offsets[i], count), dtype="<f4")


def _dense(db, group, layout, cancel):
    start = db._tree.ntrunk if group else 0
    nodes = db._tree.group if group else db._tree.trunk
    result = np.empty(layout.length, "<f4")
    for j, n in enumerate(nodes):
        if n.kind != "d":
            continue
        if j % 128 == 0:
            _cancel(cancel)
        offset = int(layout.offsets[j])
        result[offset:offset+int(layout.sizes[j])] = _node_strategy(db, group, start+j)
    return result


def _flop(db, p, cancel, limit):
    g, t = db._game, db._tree
    width = sum(g.widths)
    estimated = _admit(len(t.group), t.units[1], width, 49, t.groups, limit)
    # Root evaluation consumes every continuation. Retain only one group.
    root_bytes = _admit(len(t.trunk), t.units[0], width, 1177, 1, limit)
    if estimated + root_bytes > limit:
        raise ValueError("fixed-policy evaluation exceeds aggregate resource budget")
    _cancel(cancel)
    root = Layout(t, trunk=True)
    top = _dense(db, 0, root, cancel)
    replay = Replay(g, t, top)
    if t.groups:
        layout = Layout(t)
        for group in range(1, t.groups+1):
            _cancel(cancel)
            policy = _dense(db, group, layout, cancel)
            replay.run(layout, group, policy)
            del policy
    _cancel(cancel)
    values, actions = replay.run(root, 0, top)
    start = int(root.offsets[p.index])
    size = int(root.sizes[p.index])
    return values[p.index].copy(), actions[start:start+size].copy(), estimated+root_bytes


def _local(db, p, cancel, limit):
    g, t = db._game, db._tree
    width = sum(g.widths)
    # Iterative count before dense buffers, bounded by the already admitted tree.
    ids = []
    todo = [p.index]
    slots = 0
    while todo:
        _cancel(cancel)
        i = todo.pop()
        n = db._node(i)
        ids.append(i)
        if n.kind == "d":
            slots += len(n.edges) * g.widths[n.seat]
        todo.extend(child for _, child in reversed(n.edges))
        if len(ids) * width + slots > MAX_VISIT_CELLS:
            raise ValueError("fixed-policy evaluation exceeds prototype resource budget")
    on_river = len(p.board) == 5
    estimated = _admit(len(ids), slots, width, 1 if on_river else 49, 1, limit)
    # Game has no instance DECK; preserve the worker's canonical card order.
    from cuda.worker.game import DECK
    board = sum(1 << DECK.index(card) for card in p.board)
    if on_river:
        boards = [board]
    else:
        boards = [board] + [board | (1 << c) for c in g.cards if not board & (1 << c)]
    remap = {i: j for j, i in enumerate(ids)}
    nodes, edges = [], []
    raw = np.empty(slots, "<f4")
    offset = 0
    for j, i in enumerate(ids):
        _cancel(cancel)
        n = db._node(i)
        card = 0 if on_river else n.card+1
        nodes.append((ord(n.kind), n.seat, card, int(2*n.amount), len(edges), len(n.edges), 0, offset))
        edges.extend((move, remap[child]) for move, child in n.edges)
        if n.kind == "d":
            values = _node_strategy(db, p.group, i)
            raw[offset:offset+len(values)] = values
            offset += len(values)
    nodes = np.asarray(nodes, dtype="<i4")
    edges = np.asarray(edges, dtype="<i4")
    dead = np.asarray(boards, dtype="<u8")
    hands = np.asarray([*g.masks[0], *g.masks[1]], dtype="<u8")
    weights = np.asarray([*p.reach[0], *p.reach[1]], dtype="<f8")
    paid = np.asarray([g.pot/2 + v for v in p.paid], dtype="<f8")
    values = np.empty((len(ids), 2, width), "<f4")
    actions = np.empty_like(raw)
    strategy = np.empty_like(raw)
    f = _library().replay_position
    f.argtypes = [c_int]*5 + [c_void_p]*10
    f.restype = c_int
    if f(*g.widths, len(ids), slots, len(boards), *(a.ctypes.data for a in
        (nodes, edges, hands, dead, weights, paid, raw, values, strategy, actions))):
        raise ValueError("fixed-policy local replay failed")
    _cancel(cancel)
    n = db._node(p.index)
    count = len(n.edges)*g.widths[n.seat] if n.kind=="d" else 0
    return values[0].copy(), actions[:count].copy(), estimated


@dataclass
class _Metrics:
    values: np.ndarray
    action: np.ndarray
    estimated_bytes: int


def evaluator_identity():
    # Bind the actual native executable and the reader/reporting implementation.
    # The packaged host must also authenticate its trusted distribution manifest.
    from . import policy_archive, stream_reader, replay, stream_eval
    inputs = [Path(m.__file__) for m in (policy_archive, stream_reader, replay, stream_eval, reports)]
    inputs.extend((Path(__file__), Path(_library()._name)))
    h = sha256(EVALUATOR.encode())
    for p in inputs:
        with p.open("rb") as fp:
            h.update(file_digest(fp, "sha256").digest())
    return h.hexdigest()


def archive_stamp(db):
    # Both the still-open handle and its path must match the initial identity.
    fp = db._blocks.fp
    def stamp(s):
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns
    current = stamp(os.fstat(fp.fileno()))
    named = stamp(os.stat(fp.name))
    if current[:4] != named[:4]:
        raise ValueError("policy archive changed")
    return current, named


class PolicyMetrics:
    """One opened authenticated archive; serialize and dedup expensive work.

    Cache only successful node results; caller owns archive identity/lifetime.
    No cross-archive, process or disk cache. Cancellation between native banks
    (on a single bank, the owning process may kill safely).
    """
    def __init__(self, db, *, limit=MAX_WORK_BYTES):
        if db.meta.get("analysisProfile") != PROFILE:
            raise ValueError("not a lazy policy archive")
        if type(limit) is not int or not 0 < limit <= MAX_WORK_BYTES:
            raise ValueError("invalid evaluation budget")
        self.db, self.limit = db, limit
        self.lock = RLock()
        self.cache = OrderedDict()
        self.used = 0
        self.source = db._blocks.digest
        self.stamp = archive_stamp(db)
        self.evaluator = evaluator_identity()

    def read(self, path, cancel=None):
        key = (self.source, self.evaluator, self.db._key(path))
        _cancel(cancel)
        with self.lock:
            _cancel(cancel)
            if self.stamp != archive_stamp(self.db):
                raise ValueError("policy archive changed")
            if key in self.cache:
                self.cache.move_to_end(key)
                data = self.cache[key]
                return data, True
            p = self.db._position(key[-1])
            v, a, est = (_local if p.group else _flop)(self.db, p, cancel, self.limit)
            _cancel(cancel)
            if self.stamp != archive_stamp(self.db):
                raise ValueError("policy archive changed")
            if not np.isfinite(v).all() or not np.isfinite(a).all():
                raise ValueError("invalid fixed-policy replay result")
            data = _Metrics(v, a, est)
            size = v.nbytes+a.nbytes
            while self.cache and self.used + size > MAX_CACHE_BYTES:
                _, prev = self.cache.popitem(last=False)
                self.used -= prev.values.nbytes + prev.action.nbytes
            if size <= MAX_CACHE_BYTES:
                self.cache[key] = data
                self.used += size
            return data, False


class PolicyReports:
    """Reports facade: the default path never calls an evaluator."""
    def __init__(self, db, metrics=None, cancel=None):
        self.db, self.meta, self.metrics, self.cancel = db, db.meta, metrics, cancel
        self.state = "deferred" if metrics is None else "ready"

    def summary(self, path):
        summary = self.db.policy_summary(path)
        summary["valueStatus"] = self.state
        if self.metrics is None:
            return dict(summary, ev=[None,None], eq=[None,None])
        result, _ = self.metrics.read(path, self.cancel)
        p = self.db._position(self.db._key(path))
        masks = self.db._game.masks
        joint = [[w*o for w, o in zip(p.reach[s], _opponents(masks[s], masks[1-s], p.reach[1-s], p.dead))]
                 for s in (0,1)]
        offsets = (0,len(masks[0]))
        for index, label in enumerate(("ev","eq")):
            summary[label]=[float(np.dot(weights, result.values[index,offset:offset+len(weights)])/sum(weights))
                            if sum(weights) and not (label=="eq" and self.db._node(p.index).kind=="f") else None
                            for weights,offset in zip(joint,offsets)]
        return summary

    def page(self,path,seat,start=0):
        page = self.db.policy_page(path,seat,start)
        summary = self.summary(path)
        result = self.metrics.read(path,self.cancel)[0] if self.metrics else None
        actor = summary["actor"]==seat
        total = self.db._game.widths[seat]
        offset = self.db._game.widths[0] if seat else 0
        for j,row in enumerate(page["rows"],start):
            row.update(ev=None,eq=None,actionEv=None)
            if result is not None and row["jointMass"]:
                row.update(ev=float(result.values[0,offset+j]),
                           eq=float(result.values[1,offset+j]) if summary["eq"][seat] is not None else None)
                if actor:
                    row["actionEv"]=result.action[j::total].tolist()
        return dict(page, **summary)

    def children(self,path):
        # Always use cheap policy-only for chance menus, not 48/49 metric jobs.
        from cuda.worker.game import DECK
        parent = self.summary(path)
        steps = ([c for c in DECK if c not in parent["board"]] if parent["kind"]=="chance"
                 else range(len(parent["actions"])))
        return [self.summary([*path,step]) for step in steps]


def strategy_query(db, op, path, seat=0):
    if op not in ("node","range","chance"):
        raise ValueError("unsupported strategy-only operation")
    facade = PolicyReports(db)
    return (reports.node(facade,path) if op=="node" else
            reports.range_report(facade,path,seat) if op=="range" else
            reports.chance(facade,path))


def metric_query(db, cache, path, seat=0, cancel=None):
    # Node+seat result shares cached binary metrics with the other seat.
    _, hit = cache.read(path,cancel)
    facade = PolicyReports(db,cache,cancel)
    result = reports.range_report(facade,path,seat)
    return dict(result, evaluation=dict(method=EVALUATOR, evaluatorSha256=cache.evaluator,
                archiveSha256=cache.source, cacheHit=hit))
