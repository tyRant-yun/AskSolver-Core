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
from .stream_eval import _library, _cancel_callback
from .stream_reader import _opponents

MIB = 1 << 20
MAX_WORK_BYTES = 256*MIB
MAX_AUTO_WORK_BYTES = 512*MIB
MAX_VISIT_CELLS = 20_000_000
MAX_STREAM_VISIT_CELLS = 24_000_000_000
MAX_CACHE_BYTES = 8*MIB
MAX_FRONTIER_CACHE_BYTES = 8*MIB
MAX_EQUITY_CACHE_BYTES = 4*MIB
PROFILE = "fixed-policy-lazy/1"
EVALUATOR = "fixed-subtree-native/1"



class ResourceBudgetExceeded(ValueError):
    def __init__(self, message, code="VALUE_RESOURCE_LIMIT"):
        super().__init__(message)
        self.code = code


class HostSampleFailed(RuntimeError):
    """No trustworthy physical/commit headroom measurement is available."""


def _host_room():
    # Dynamic host reserve before each incremental scratch allocation.
    if os.name == "nt":
        from .candidate import Failure, available
        try:
            return available()
        except (Failure, OSError) as exc:
            raise HostSampleFailed("fixed-policy host memory cannot be sampled") from exc
    try:
        with open("/proc/meminfo", "r", encoding="ascii") as fp:
            for line in fp:
                if line.startswith("MemAvailable:"):
                    free = int(line.split()[1])*1024
                    return max(0, free-max(free//8,768*MIB))
    except (OSError, ValueError, IndexError) as exc:
        raise HostSampleFailed("fixed-policy host memory cannot be sampled") from exc
    raise HostSampleFailed("fixed-policy host memory cannot be sampled")


@dataclass(frozen=True)
class _Workspace:
    # Only the hybrid owner may omit the total. The explicit CLI and
    # standalone evaluators keep their original 256 MiB ceiling.
    total: int | None
    reserved: int = 0

    @property
    def limit(self):
        return (MAX_AUTO_WORK_BYTES if self.total is None else self.total) - self.reserved

    def admit(self, needed, message="fixed-policy evaluation exceeds resource budget",
              code="VALUE_LIMIT_WORKSPACE"):
        if needed > self.limit:
            raise ResourceBudgetExceeded(message, code)
        room = _host_room()
        if self.total is None:
            # One heavy scheduler per host, but other readers/processes may
            # coexist. Only grow beyond the legacy allowance within half of
            # current post-reserve headroom. Never allocate the ceiling.
            room = min(room, max(MAX_WORK_BYTES, room // 2) - self.reserved)
        if needed > room:
            raise ResourceBudgetExceeded(message, "VALUE_LIMIT_HOST")

    def less(self, occupied):
        return _Workspace(self.total, self.reserved + occupied)


def _workspace(limit):
    if isinstance(limit, _Workspace):
        return limit
    if type(limit) is not int or not 0 < limit <= MAX_WORK_BYTES:
        raise ValueError("invalid evaluation budget")
    return _Workspace(limit)


def _cancel(cancel):
    if cancel and cancel():
        raise InterruptedError("fixed-policy evaluation cancelled")


def _admit(nodes, units, width, board_count, visits=1, limit=MAX_WORK_BYTES):
    # Conservative incremental estimated workspace, not an OS-enforced cap.
    # Dense policy, native scratch, materialized values, board rank rows and
    # Python + native descriptor overhead. Reject before allocation.
    if (nodes * width + units) * visits > MAX_VISIT_CELLS:
        raise ResourceBudgetExceeded("fixed-policy evaluation exceeds partition resource budget",
                                     "VALUE_LIMIT_GROUP_CELLS")
    estimated = nodes * (256 + 8 * width) + 20 * units + 64 * board_count * width + 16*MIB
    _workspace(limit).admit(estimated)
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


class FlopFrontiers:
    """Bounded, disposable FP64 prefix of completed physical turn banks.

    One owning authenticated PolicyMetrics; no persisted values, no partial
    bank published, merges in canonical deck order to preserve accumulation.
    """
    def __init__(self, db, limit=MAX_FRONTIER_CACHE_BYTES):
        self.stamp = archive_stamp(db)
        self.limit = limit
        self.sums = None
        self.completed = 0
        self.bank_runs = 0

    def commit(self, db, group, result, cancel):
        _cancel(cancel)
        if self.stamp != archive_stamp(db) or group != self.completed+1:
            raise ValueError("changed or out-of-order policy frontier")
        if result.nbytes > self.limit:
            raise ResourceBudgetExceeded("frontier cache exceeds budget", "VALUE_LIMIT_FRONTIER")
        if (not np.isfinite(result).all() or self.sums is not None and
            (result.shape!=self.sums.shape or result.dtype!=self.sums.dtype)):
            raise ValueError("invalid policy frontier")
        # Construct a new verified immutable snapshot; failed addition or
        # cancellation cannot leave the old committed prefix partially changed.
        with np.errstate(over="raise",invalid="raise"):
            merged=result.copy() if self.sums is None else self.sums+result
        if not np.isfinite(merged).all():
            raise ValueError("invalid policy frontier sum")
        _cancel(cancel)
        if self.stamp!=archive_stamp(db):
            raise ValueError("policy frontier changed")
        merged.flags.writeable=False
        self.sums=merged
        self.completed=group
        self.bank_runs+=1


def _flop(db, p, cancel, limit, frontiers=None, progress=None, cooperative=False):
    g, t = db._game, db._tree
    width = sum(g.widths)
    frontier_bytes=len(t.frontier)*width*8
    retained=frontiers is not None and frontier_bytes<=frontiers.limit
    if cooperative and not retained:
        raise ResourceBudgetExceeded("cooperative frontier exceeds retained cache budget", "VALUE_LIMIT_FRONTIER")
    if cooperative and (len(t.group)*width+t.units[1])*t.groups>MAX_STREAM_VISIT_CELLS:
        raise ResourceBudgetExceeded("fixed-policy total work exceeds streaming limit", "VALUE_LIMIT_TOTAL_CELLS")
    if retained and frontiers.stamp!=archive_stamp(db):
        raise ValueError("policy frontier changed")
    cached=frontiers.completed if retained else 0
    # Each native call owns its rank rows until it returns. Keep the
    # entire conservative trunk charge except those 1,177 rows during
    # group replay, including both margins and atomic frontier scratch.
    budget = _workspace(limit)
    extra = frontier_bytes * (5 if retained else 2)
    root_bytes = _admit(len(t.trunk), t.units[0], width, 1177, 1, budget)
    root_ranks = 64 * 1177 * width
    resident = root_bytes - root_ranks + extra
    estimated = (_admit(len(t.group), t.units[1], width, 49, 1 if cooperative else t.groups, budget)
                 if cached < t.groups else 0)
    peak = resident + max(root_ranks, estimated)
    budget.admit(peak, "fixed-policy evaluation exceeds aggregate resource budget")
    _cancel(cancel)
    root = Layout(t, trunk=True)
    top = _dense(db, 0, root, cancel)
    replay = Replay(g, t, top)
    if cached:
        if frontiers.sums is None or frontiers.sums.shape!=replay.sums.shape:
            raise ValueError("invalid cached policy frontier shape")
        replay.sums[:]=frontiers.sums
    if cached<t.groups:
        layout = Layout(t)
        for group in range(cached+1, t.groups+1):
            _cancel(cancel)
            budget.less(resident).admit(estimated)
            policy = _dense(db, group, layout, cancel)
            if retained:
                # Replay can be cancelled during a bank; only merge private
                # completed scratch, never a partial accumulator.
                bank=replay.fork()
                bank.run(layout,group,policy,projection="summary",cancel=cancel)
                frontiers.commit(db,group,bank.sums,cancel)
                replay.sums[:]=frontiers.sums
                del bank
            else:
                replay.run(layout,group,policy,projection="summary",cancel=cancel)
            del policy
            if progress:
                progress(group,t.groups)
        del layout
    _cancel(cancel)
    budget.less(resident).admit(root_ranks)
    values,actions=replay.run(root,0,top,projection="selected",target=p.index,cancel=cancel)
    return values[0],actions,peak


def _local(db, p, cancel, limit, frontier_values=None):
    g, t = db._game, db._tree
    width = sum(g.widths)
    _workspace(limit).admit(16*MIB+1)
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
        if n.kind != 'c' or frontier_values is None:
            todo.extend(child for _, child in reversed(n.edges))
        if len(ids) * width + slots > MAX_VISIT_CELLS:
            raise ResourceBudgetExceeded("fixed-policy evaluation exceeds partition resource budget",
                                         "VALUE_LIMIT_GROUP_CELLS")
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
    fronts = []
    for j, i in enumerate(ids):
        _cancel(cancel)
        n = db._node(i)
        card = 0 if on_river else n.card+1
        if n.kind == "c" and frontier_values is not None:
            nodes.append((ord(n.kind), n.seat, card, int(2*n.amount), len(edges), 0, len(fronts), offset))
            fronts.append(frontier_values[i])
        else:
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
    # Only selected root display output, not all descendant value/strategy
    # planes. Raw policy and traversal scratch remain exact.
    n = db._node(p.index)
    count = len(n.edges)*g.widths[n.seat] if n.kind=="d" else 0
    values = np.empty((2, width), "<f4")
    actions = np.empty(count, "<f4")
    f = _library().replay_selected_position
    f.argtypes = [c_int]*6 + [c_void_p]*13
    f.restype = c_int
    frontier = np.asarray(fronts,dtype="<f8")
    centred = np.empty(width,"<f8")
    interrupt = _cancel_callback(cancel)
    status = f(*g.widths, len(ids), slots, len(boards), int(frontier_values is not None),
               *(a.ctypes.data if a is not None else None for a in
                 (nodes, edges, hands, dead, weights, paid, raw, values, None, actions, frontier, centred)),
               interrupt)
    if status==2:
        raise InterruptedError("fixed-policy local replay cancelled")
    if status == 3:
        raise MemoryError("fixed-policy local allocation failed")
    if status:
        raise ValueError("fixed-policy local replay failed")
    _cancel(cancel)
    return values, actions, estimated, centred




def _frontier_paths(db,path):
    # Enumerate only decisions below this requested physical node until the
    # next chance (never skip zero-probability legal continuations).
    todo=[(tuple(path),db._position(tuple(path)).index)]
    while todo:
        prefix,i=todo.pop()
        n=db._node(i)
        if n.kind=="c":
            yield prefix,i
        elif n.kind=="d":
            todo.extend((prefix+(k,),child) for k,(_,child) in reversed(list(enumerate(n.edges))))


def _turn_stream(db,p,path,cancel,limit):
    from cuda.worker.game import DECK
    width=sum(db._game.widths)
    # Retain only counterfactual frontier sums, not descendant value planes.
    roots=[]
    budget = _workspace(limit)
    for item in _frontier_paths(db,path):
        budget.admit((len(roots)+1)*(width*16+512)+16*MIB+1,
                     "turn frontier exceeds resource budget", "VALUE_LIMIT_FRONTIER")
        roots.append(item)
    bound=len(roots)*(width*16+512)+16*MIB
    scratch = budget.less(bound)
    sums={i:np.zeros(width,"<f8") for _,i in roots}
    river_cards=[c for c in DECK if c not in p.board]
    peak=bound
    for prefix,i in roots:
        for card in river_cards:
            _cancel(cancel)
            child=db._position(prefix+(card,))
            _,_,estimate,centred=_local(db,child,cancel,scratch)
            sums[i]+=centred
            peak=max(peak,bound+estimate)
    v,a,estimate,centred=_local(db,p,cancel,scratch,sums)
    return v,a,max(peak,bound+estimate),centred


def _eval_local(db,p,path,cancel,limit):
    try:
        return _local(db,p,cancel,limit)
    except ResourceBudgetExceeded:
        if len(p.board)!=4:
            raise
        return _turn_stream(db,p,path,cancel,limit)


def _flop_stream(db,p,path,cancel,limit):
    from cuda.worker.game import DECK
    g,t=db._game,db._tree
    width=sum(g.widths)
    # Count only descendant frontiers of the requested flop position. A late
    # flop branch need not inherit the whole-tree work ceiling.
    requested=[]
    work=0
    for prefix,i in _frontier_paths(db,path):
        requested.append((prefix,i))
        todo=[db._node(i).edges[0][1]]
        while todo:
            _cancel(cancel)
            node=db._node(todo.pop())
            work+=width+(len(node.edges)*g.widths[node.seat] if node.kind=="d" else 0)
            if work*t.groups>MAX_STREAM_VISIT_CELLS:
                raise ResourceBudgetExceeded("fixed-policy total work exceeds streaming limit", "VALUE_LIMIT_TOTAL_CELLS")
            todo.extend(child for _,child in node.edges)
    root_bound=_admit(len(t.trunk),t.units[0],width,1177,1,limit)
    root=Layout(t,trunk=True)
    top=_dense(db,0,root,cancel)
    replay=Replay(g,t,top)
    resident=16*MIB+top.nbytes+3*replay.weights.nbytes+root.nodes.nbytes+root.edges.nbytes
    budget = _workspace(limit)
    budget.admit(resident+1, "flop frontier exceeds resource budget", "VALUE_LIMIT_FRONTIER")
    scratch = budget.less(resident)
    starts={i:j for j,(i,_,_) in enumerate(t.frontier)}
    peak=root_bound
    for prefix,i in requested:
        for card in DECK:
            if card in p.board:
                continue
            _cancel(cancel)
            child_path=prefix+(card,)
            child=db._position(child_path)
            _,_,estimate,centred=_eval_local(db,child,child_path,cancel,scratch)
            replay.sums[starts[i]]+=centred
            peak=max(peak,resident+estimate)
    _cancel(cancel)
    _admit(len(t.trunk),t.units[0],width,1177,1,limit)
    values,actions=replay.run(root,0,top,projection="selected",target=p.index,cancel=cancel)
    # Siblings outside selected subtree may omit sums. Only selected node
    # may be returned; CFR/BR/whole-game scope must never use them.
    return values[0],actions,peak


@dataclass
class _Metrics:
    values: np.ndarray
    action: np.ndarray
    estimated_bytes: int
    route: str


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


def _check_projection_source(db, cache):
    # Identical policy words can belong to different weighted ranges.
    # Hybrid projections also carry the original manifest and file stamp.
    if db._blocks.digest != cache.source:
        raise ValueError("policy archive mismatch")
    if archive_stamp(db) != cache.stamp:
        raise ValueError("policy archive changed")


class PolicyMetrics:
    """One opened authenticated archive; serialize and dedup expensive work.

    Cache only successful node results; caller owns archive identity/lifetime.
    No cross-archive, process or disk cache. Cancellation between native banks
    (on a single bank, the owning process may kill safely).
    """
    def __init__(self, db, *, limit=MAX_WORK_BYTES):
        if db.meta.get("analysisProfile") != PROFILE:
            raise ValueError("not a lazy policy archive")
        self.budget = _workspace(limit)
        self.db, self.limit = db, self.budget.limit
        self.lock = RLock()
        self.cache = OrderedDict()
        self.used = 0
        self.source = db._blocks.digest
        self.stamp = archive_stamp(db)
        self.evaluator = evaluator_identity()
        self.frontiers = FlopFrontiers(db)

    def read(self, path, cancel=None, *, progress=None, cooperative=False):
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
            start_cards=len(self.db._game.board)
            if start_cards==5:
                v,a,est,_=_local(self.db,p,cancel,self.budget);route="local"
            elif start_cards==4 and not p.group:
                # A direct turn's group is a physical river bank. Its trunk
                # chance has only a representative template edge, so evaluating
                # as a flop or as one arbitrary river would be wrong.
                v,a,est,_=_turn_stream(self.db,p,key[-1],cancel,self.budget);route="river-frontiers"
            elif p.group:
                try:
                    v,a,est,_=_local(self.db,p,cancel,self.budget); route="local"
                except ResourceBudgetExceeded:
                    if len(p.board)!=4:
                        raise
                    v,a,est,_=_turn_stream(self.db,p,key[-1],cancel,self.budget); route="river-frontiers"
            else:
                try:
                    v,a,est=_flop(self.db,p,cancel,self.budget,self.frontiers,progress,cooperative); route="bulk-bank"
                except ResourceBudgetExceeded:
                    # Cooperative jobs may not silently fall back to a long
                    # restart-only whole-root path. Report its bounded limit.
                    if cooperative:
                        raise
                    v,a,est=_flop_stream(self.db,p,key[-1],cancel,self.budget); route="turn-frontiers"
            _cancel(cancel)
            if self.stamp != archive_stamp(self.db):
                raise ValueError("policy archive changed")
            if not np.isfinite(v).all() or not np.isfinite(a).all():
                raise ValueError("invalid fixed-policy replay result")
            data = _Metrics(v, a, est, route)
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
        if metrics is not None:
            _check_projection_source(db, metrics)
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
    if op not in ("node","range","chance","chance-menu"):
        raise ValueError("unsupported strategy-only operation")
    if op == "chance-menu":
        return reports.chance_menu(db,path)
    facade = PolicyReports(db)
    return (reports.node(facade,path) if op=="node" else
            reports.range_report(facade,path,seat) if op=="range" else
            reports.chance(facade,path))


def metric_query(db, cache, path, seat=0, cancel=None):
    # Node+seat result shares cached binary metrics with the other seat.
    facade = PolicyReports(db,cache,cancel)
    metrics, hit = cache.read(path,cancel)
    result = reports.range_report(facade,path,seat)
    _cancel(cancel)
    _check_projection_source(db, cache)
    return dict(result, evaluation=dict(method=EVALUATOR, evaluatorSha256=cache.evaluator,
                archiveSha256=cache.source, cacheHit=hit, route=metrics.route, estimatedBytes=metrics.estimated_bytes))
