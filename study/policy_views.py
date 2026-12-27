"""Fixed saved-policy evaluation, separated from fast strategy/reach queries.

No training, no best-response update, no silent approximate or zero values.
Proof-stage evaluator: bounded flop-bank streaming and turn/river-local subtree.
"""
from collections import OrderedDict
from ctypes import c_double, c_int, c_void_p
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
MAX_WIRE_BYTES = (1 << 53)-1
MAX_VISIT_CELLS = 20_000_000
MAX_STREAM_VISIT_CELLS = 24_000_000_000
MAX_CACHE_BYTES = 8*MIB
MAX_FRONTIER_CACHE_BYTES = 8*MIB
# Temporary coalescing buffers are part of the existing 16 MiB arena.
_PLANE_WORDS = 64 * 1024
_PLANE_ACTIONS = 512
MAX_EQUITY_CACHE_BYTES = 4*MIB
PROFILE = "fixed-policy-lazy/1"
EVALUATOR = "fixed-subtree-native/1"



class ResourceBudgetExceeded(ValueError):
    def __init__(self, message, code="VALUE_RESOURCE_LIMIT", **detail):
        super().__init__(message)
        self.code = code
        self.detail = detail


def _cell_limit(nodes, units, widths, visits, stage, *, partial=False, group=0):
    total = stage in ("flop-total", "attribution")
    return ResourceBudgetExceeded("fixed-policy evaluation exceeds visit budget",
        "VALUE_LIMIT_TOTAL_CELLS" if total else "VALUE_LIMIT_GROUP_CELLS",
        stage=stage, unit="cells", required=(nodes*sum(widths)+units)*visits,
        limit=MAX_STREAM_VISIT_CELLS if total else MAX_VISIT_CELLS,
        nodes=nodes, widths=list(widths), actionSlots=units, visits=visits,
        **({"group": group} if group else {}), **({"partial": True} if partial else {}))


class HostSampleFailed(RuntimeError):
    """No trustworthy physical/commit headroom measurement is available."""


def metric_failure(exc):
    """Typed, sanitized optional extension of the original standalone JSONL refusal."""
    if isinstance(exc, ResourceBudgetExceeded):
        return dict(error="fixed-policy resource budget exceeded", reason=exc.code,
                    **({"limitDetail":exc.detail} if exc.detail else {}))
    if isinstance(exc, HostSampleFailed):
        return dict(error="fixed-policy host memory cannot be sampled", reason="VALUE_HOST_SAMPLE_FAILED")
    if isinstance(exc, MemoryError):
        return dict(error="fixed-policy allocation failed", reason="VALUE_ALLOCATION_FAILED")
    return None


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
    # The wire constraint is for exact JS <-> Python integer transport.
    # An omitted total is admitted incrementally, never preallocated.
    total: int | None
    reserved: int = 0

    @property
    def limit(self):
        return (MAX_WIRE_BYTES if self.total is None else self.total) - self.reserved

    def admit(self, needed, message="fixed-policy evaluation exceeds resource budget",
              code="VALUE_LIMIT_WORKSPACE", *, stage="workspace", **info):
        if needed > self.limit:
            raise ResourceBudgetExceeded(message, code, stage=stage, unit="bytes",
                                         required=needed, limit=max(0, self.limit), **info)
        room = _host_room()
        if self.total is None or self.total > MAX_WORK_BYTES:
            # One heavy scheduler per host, but other readers/processes may
            # coexist. Only grow beyond the legacy allowance within half of
            # current post-reserve headroom. Never allocate the ceiling.
            room = min(room, max(MAX_WORK_BYTES, room // 2) - self.reserved)
        if needed > room:
            raise ResourceBudgetExceeded(message, "VALUE_LIMIT_HOST", stage=stage, unit="bytes",
                                         required=needed, limit=max(0, room), **info)

    def less(self, occupied):
        return _Workspace(self.total, self.reserved + occupied)


def _workspace(limit):
    if isinstance(limit, _Workspace):
        return limit
    if limit is not None and (type(limit) is not int or not 0 < limit <= MAX_WIRE_BYTES):
        raise ValueError("invalid evaluation budget")
    return _Workspace(limit)


def _cancel(cancel):
    if cancel and cancel():
        raise InterruptedError("fixed-policy evaluation cancelled")


def _admit(nodes, units, width, board_count, visits=1, limit=MAX_WORK_BYTES, *, widths=None, stage="local", group=0):
    # Conservative incremental estimated workspace, not an OS-enforced cap.
    # Dense policy, native scratch, materialized values, board rank rows and
    # Python + native descriptor overhead. Reject before allocation.
    if (nodes * width + units) * visits > MAX_VISIT_CELLS:
        if widths is not None:
            raise _cell_limit(nodes, units, widths, visits, stage, group=group)
        raise ResourceBudgetExceeded("fixed-policy evaluation exceeds partition resource budget",
                                     "VALUE_LIMIT_GROUP_CELLS")
    estimated = nodes * (256 + 8 * width) + 20 * units + 64 * board_count * width + 16*MIB
    _workspace(limit).admit(estimated, stage=stage, **({"group": group} if group else {}))
    return estimated


def _node_strategy(db, group, i):
    n = db._node(i)
    count = len(n.edges) * db._game.widths[n.seat]
    return np.asarray(db._read(group, "strategies", db._offsets[i], count), dtype="<f4")


def _policy_plane(db, group, ids, length, cancel):
    """Read a dense FP32 plane in descriptor order, including blocked lanes.

    A flop bank is physically river-first, then turn. Coalesce only adjacent
    ranges and use the same authenticated chunk reader and private-hand
    offsets as a single decision. Never bridge a gap in a selected subtree.
    """
    from .policy_archive import PolicyStudy, PolicyBlocks, MAX_LAYOUT_CACHE_BYTES
    blocks = getattr(db, "_blocks", None)
    bulk = (group and type(db) is PolicyStudy and type(blocks) is PolicyBlocks
            and not blocks.current and blocks.layout_group_bytes <= MAX_LAYOUT_CACHE_BYTES)
    if bulk and (type(group) is not int or not 1 <= group <= db._tree.groups
                 or db._tree is not blocks.tree or db._game is not blocks.game):
        raise ValueError("invalid physical bank identity")
    out = np.empty(length, "<f4")
    masks = {}
    pending = []
    base = end = start = offset = 0

    def flush():
        if not pending:
            return
        _cancel(cancel)
        words = blocks.physical_words(blocks.bases[group] + base, end - base)
        keep = np.concatenate(pending)
        if (len(keep) != offset-start or np.count_nonzero(keep) != len(words)
                or not np.isfinite(words).all()):
            raise ValueError("invalid strategy span")
        dest = out[start:offset]
        dest.fill(0)
        dest[keep] = words
        pending.clear()

    for j, i in enumerate(ids):
        if j % 128 == 0:
            _cancel(cancel)
        node = db._node(i)
        if node.kind != "d":
            continue
        seat, k = node.seat, len(node.edges)
        width = db._game.widths[seat]
        size = k * width
        if offset + size > length:
            raise ValueError("invalid policy plane size")
        if not bulk or size > _PLANE_WORDS or k > _PLANE_ACTIONS:
            flush()
            out[offset:offset+size] = _node_strategy(db, group, i)
            offset += size
            continue
        # The offset and node identity checks mirror PolicyBlocks.read.
        index, actual = blocks.offset_map[1][db._offsets[i]]
        if i != index or node is not actual:
            raise ValueError("wrong physical decision identity")
        local, pitch, inverse = blocks._policy_address(group, seat, blocks.tree.keys[i])
        key = seat, node.card
        if key not in masks:
            # layout_inverse enumerates live hands in the original order.
            keep = inverse != 65535
            if len(keep) != width or not np.array_equal(inverse[keep], np.arange(pitch)):
                raise ValueError("unexpected policy permutation")
            masks[key] = (pitch, keep)
        expected, keep = masks[key]
        if pitch != expected or local + k*pitch > blocks.bank_counts[group-1][0]:
            raise ValueError("invalid policy row pitch or address")
        # Bound extra raw and mask buffers within the existing plane charge.
        if pending and (local != end or offset-start+size > _PLANE_WORDS
                        or len(pending)+k > _PLANE_ACTIONS):
            flush()
        if not pending:
            base, start = local, offset
        pending.extend([keep]*k)
        end = local + k*pitch
        offset += size
    flush()
    if offset != length:
        raise ValueError("incomplete policy plane")
    return out


def _dense(db, group, layout, cancel):
    start = db._tree.ntrunk if group else 0
    nodes = db._tree.group if group else db._tree.trunk
    return _policy_plane(db, group, range(start, start+len(nodes)), layout.length, cancel)


class FlopFrontiers:
    """One authenticated FP64 prefix per independent flop continuation.

    A foreground branch may advance ahead of its siblings. Global progress
    always counts complete physical turn banks across *all* continuations.
    No partial result is exposed to a caller or added twice on resumption.
    """
    def __init__(self, db, limit=MAX_FRONTIER_CACHE_BYTES):
        self.stamp = archive_stamp(db)
        self.limit = limit
        self.sums = None
        self.completed = 0
        self.bank_runs = 0
        self.partitioned = False
        # A byte per continuation only while different prefixes coexist.
        self.through = None

    def commit(self, db, group, result, cancel, rows=None):
        _cancel(cancel)
        count, width = len(db._tree.frontier), sum(db._game.widths)
        if self.stamp != archive_stamp(db) or not 1 <= group <= db._tree.groups:
            raise ValueError("changed or out-of-order policy frontier")
        if count * width * 8 > self.limit:
            raise ResourceBudgetExceeded("frontier cache exceeds budget", "VALUE_LIMIT_FRONTIER")
        if (result.dtype != np.float64 or result.shape != (count if rows is None else len(rows), width)
                or not np.isfinite(result).all()):
            raise ValueError("invalid policy frontier")
        # Allocate before publication. Both the prior snapshot and its coverage
        # must survive a cancelled native call, overflow or failed allocation.
        through = None
        completed = group
        with np.errstate(over="raise", invalid="raise"):
            if rows is None:
                if self.through is not None or group != self.completed + 1:
                    raise ValueError("out-of-order whole turn bank")
                merged = result.copy() if self.sums is None else self.sums + result
            else:
                if not rows:
                    raise ValueError("empty policy frontier")
                prefix = bytearray(self.through or bytes([self.completed]) * count)
                merged = np.zeros((count, width)) if self.sums is None else self.sums.copy()
                for j, row in enumerate(rows):
                    if not 0 <= row < count or prefix[row] != group - 1:
                        raise ValueError("out-of-order policy branch")
                    merged[row] += result[j]
                    prefix[row] = group
                completed = min(prefix)
                if max(prefix) != completed:
                    through = bytes(prefix)
        if not np.isfinite(merged).all():
            raise ValueError("invalid policy frontier sum")
        _cancel(cancel)
        if self.stamp != archive_stamp(db):
            raise ValueError("policy frontier changed")
        merged.flags.writeable = False
        self.bank_runs += completed - self.completed
        self.sums, self.completed, self.through = merged, completed, through


class _FlopSelection:
    """Identify complete continuation trees by physical chance node, never by reach."""

    def __init__(self, db, path, frontiers, cancel):
        tree, widths = db._tree, db._game.widths
        self.paths = _partition_turns(db)
        self.wanted = tuple(j for j, prefix in enumerate(self.paths) if prefix[:len(path)] == path)
        self.through = frontiers.through or bytes([frontiers.completed]) * len(self.paths)
        self.completed = min((self.through[j] for j in self.wanted), default=tree.groups)
        # A terminal action or all-in may have no continuation. No sibling
        # branch may contribute to the selected display, even if uncomputed.
        starts = [tree.trunk[i].edges[0][1] - tree.ntrunk for i, _, _ in tree.frontier]
        starts.append(len(tree.group))
        if starts[0] or any(a >= b for a, b in zip(starts, starts[1:])):
            raise ValueError("invalid flop continuation boundaries")
        self.ranges = {}
        self.nodes = self.units = 0
        self.pending_nodes = self.pending_units = 0
        for j in self.wanted:
            self.ranges[j] = span = range(starts[j], starts[j + 1])
            slots = 0
            for i in span:
                if i % 128 == 0:
                    _cancel(cancel)
                node = tree.group[i]
                if any(child - tree.ntrunk not in span for _, child in node.edges):
                    raise ValueError("cross-branch continuation")
                if node.kind == "d":
                    slots += len(node.edges) * widths[node.seat]
            self.nodes += len(span)
            self.units += slots
            if self.through[j] < tree.groups:
                self.pending_nodes += len(span)
                self.pending_units += slots

    def missing(self, group):
        return tuple(j for j in self.wanted if self.through[j] < group)


class _BranchLayout:
    """Dense descriptor subset for the existing native summary projection."""

    trunk = False

    def __init__(self, tree, scope, rows, cancel):
        self.starts = np.empty(len(rows), "<i4")
        self.ranges = [scope.ranges[j] for j in rows]
        count = sum(map(len, self.ranges))
        self.nodes = np.empty((count, 8), "<i4")
        self.edges = np.empty((count - len(rows), 2), "<i4")
        idx = edge = slots = 0
        for j, span in enumerate(self.ranges):
            self.starts[j] = idx
            shift = idx - tree.ntrunk - span.start
            for i in span:
                if idx % 128 == 0:
                    _cancel(cancel)
                n = tree.group[i]
                self.nodes[idx] = ord(n.kind), n.seat, n.card + 1, int(2*n.amount), edge, len(n.edges), n.offset, slots
                idx += 1
                for move, child in n.edges:
                    self.edges[edge] = move, child + shift
                    edge += 1
                if n.kind == "d":
                    slots += len(n.edges) * tree.widths[n.seat]
        if edge != len(self.edges):
            raise ValueError("invalid branch edge count")
        self.length = slots

    def policy(self, db, group, cancel):
        ids = (db._tree.ntrunk + i for span in self.ranges for i in span)
        return _policy_plane(db, group, ids, self.length, cancel)


def _partition_turns(db):
    """Pair every flop frontier with its complete action path in the same bank."""
    roots = {i: prefix for prefix, i in _frontier_paths(db, ())}
    if len(roots) != len(db._tree.frontier) or any(i not in roots for i, _, _ in db._tree.frontier):
        raise ValueError("incomplete flop frontier")
    return tuple(roots[i] for i, _, _ in db._tree.frontier)


def _partitioned_bank(db, group, paths, bank, cancel, budget):
    # Each branch has its own flop reach. No averaging, renormalization
    # across branches or merging until this physical turn is complete.
    from cuda.worker.game import DECK
    card = DECK[db._game.cards[group-1]]
    peak = 0
    for j, prefix in enumerate(paths):
        _cancel(cancel)
        path = prefix + (card,)
        child = db._position(path)
        if child.group != group:
            raise ValueError("wrong physical turn bank")
        _, _, estimate, centred = _eval_local(db, child, path, cancel, budget)
        bank.sums[j] = centred
        peak = max(peak, estimate)
    return peak


# Small trees already fit the serial reader. For a large root query use
# the same native physical-policy reader as a value-only Full writer.
_MIN_PHYSICAL_CELLS = 1 << 17


class _PhysicalTurns:
    """One query, one authenticated file, immutable descriptors across turns."""

    def __init__(self, db, replay, split, budget, cancel, native, scope):
        from .stream_eval import _template
        self.db, self.split, self.native = db, split, native
        tree, game = db._tree, db._game
        width = sum(game.widths)
        # A single traversal is still subject to every existing visit limit.
        # Account separately for Python template construction and retention.
        self.metadata = 8*MIB + len(tree.group)*640 + len(tree.frontier)*1024 + 2*replay.sums.nbytes
        budget.admit(self.metadata)
        _cancel(cancel)
        nodes, edges = _template(tree, False)
        first = [tree.trunk[i].edges[0][1]-tree.ntrunk for i, _, _ in tree.frontier]
        if not first or first[0] or first != sorted(set(first)) or first[-1] >= len(nodes):
            raise ValueError("invalid physical turn roots")
        # A physical bank stores independent continuations in tree order.
        # Coalesce adjacent roots of equal depth only. Skipped ranges still
        # advance both physical cursors, never read their strategy or mix EV.
        self.scope = scope
        depth = bytearray(len(first))
        if scope:
            depth[:] = bytes([tree.groups])*len(first)
            for j in scope.wanted:
                depth[j] = scope.through[j]
        self.weights = replay.weights
        if split:
            # Match the serial partition reader's fsum and action order.
            self.weights = np.zeros_like(replay.weights)
            paths = scope.paths if scope else _partition_turns(db)
            for j, path in enumerate(paths):
                if depth[j] < tree.groups:
                    _cancel(cancel)
                    pos = db._position(path)
                    self.weights[j] = [*pos.reach[0], *pos.reach[1]]
        self.hands = replay.hands
        self.parts = []
        self.per_task = 0
        boundaries = [0] + [i for i in range(1, len(first)) if depth[i-1] != depth[i]
                            or (split and depth[i] < tree.groups)] + [len(first)]
        first.append(len(nodes))
        for begin, end in zip(boundaries, boundaries[1:]):
            _cancel(cancel)
            lo, hi = first[begin], first[end]
            rows = nodes[lo:hi].copy()
            start = int(rows[0, 4])
            links = edges[start:int(rows[-1, 4]+rows[-1, 5])].copy()
            rows[:, 4] -= start
            links[:, 1] -= lo
            if len(links) and (links[:, 1].min() < 0 or links[:, 1].max() >= len(rows)):
                raise ValueError("physical turn partition crosses a continuation")
            starts = np.asarray(first[begin:end], "<i4") - lo
            # Full's value-only ABI writes exactly one display per turn row.
            # No strategy or action output is requested.
            turn = rows[:, 2] == 0
            count = int(turn.sum())
            rows[turn, 6] = np.arange(count)
            rows[:, 7] -= rows[0, 7]
            actions = rows[rows[:, 0] == ord("d")]
            by_card = np.zeros((2, 49), np.int64)
            np.add.at(by_card, (actions[:, 1], actions[:, 2]), actions[:, 5])
            slots = int(by_card.sum(axis=1) @ np.asarray(game.widths))
            self.parts.append((begin, end, depth[begin], rows, links, starts, count, by_card, slots))
            if depth[begin] == tree.groups:
                continue
            part = _admit(len(rows), slots, width, 49, 1, budget.less(self.metadata),
                          widths=game.widths, stage="turn-bank")
            # Include two private decoded chunks, codec and thread scratch,
            # masked reaches, ordered FP64 results and the temporary displays.
            self.per_task = max(self.per_task, part + 16*MIB + 2*replay.sums.nbytes + 8*count*width)

    def _read(self, start, out, cache, cancelled):
        from .policy_archive import CHUNK, _decode_one
        blocks = self.db._blocks
        at = 0
        while at < len(out):
            _cancel(cancelled)
            index, local = divmod(start+at, CHUNK//4)
            if index not in cache:
                # Serialize seeks on the authenticated file. Decompression,
                # checksum and unshuffle operate on private immutable bytes.
                with blocks.lock:
                    data = blocks._raw_chunk(index)
                if len(cache) == 2:
                    cache.pop(next(iter(cache)))
                cache[index] = _decode_one(*data)
                with blocks.lock:
                    blocks.loads += 1
            source = cache[index]
            n = min(len(source)-local, len(out)-at)
            if n <= 0:
                raise ValueError("invalid physical frontier chunk")
            out[at:at+n] = source[local:local+n]
            at += n

    def run(self, group, budget, cancelled):
        _cancel(cancelled)
        budget.admit(self.per_task, stage="turn-bank", group=group)
        game, blocks = self.db._game, self.db._blocks
        turn = game.cards[group-1]
        dead = sum(1 << c for c in game.board) | (1 << turn)
        boards = np.array([dead] + [dead | (1 << c) for c in game.cards if c != turn], "<u8")
        weights = self.weights
        if self.split:
            weights = self.weights.copy()
            weights[:, (self.hands & np.uint64(1 << turn)) != 0] = 0.
        missing = self.scope.missing(group) if self.scope else range(len(weights))
        result = np.empty((len(missing), len(self.hands)), "<f8")
        written = 0
        total, split, pitches = blocks.bank_counts[group-1]
        cursor = [0, split]
        cache = {}
        interrupt = _cancel_callback(cancelled)
        for begin, end, depth, nodes, edges, starts, count, arities, slots in self.parts:
            _cancel(cancelled)
            budget.admit(self.per_task, stage="turn-bank", group=group)
            # Physical order is all rivers, then all turns. A complete
            # continuation consumes one contiguous run in each half.
            sizes = arities * np.asarray(pitches)
            river = int(sizes[:, 1:].sum())
            prefix = int(sizes[:, 0].sum())
            if cursor[0]+river > split or cursor[1]+prefix > total or river+prefix > slots:
                raise ValueError("physical frontier extends past policy bank")
            river_at, prefix_at = cursor
            cursor[0] += river
            cursor[1] += prefix
            if group <= depth:
                continue
            stop = written + end - begin
            if stop > len(missing) or missing[written] != begin or missing[stop-1] != end-1:
                raise ValueError("physical frontier columns changed")
            raw = np.empty(river+prefix, "<f4")
            self._read(blocks.bases[group]+river_at, raw[:river], cache, cancelled)
            self._read(blocks.bases[group]+prefix_at, raw[river:], cache, cancelled)
            reach, sums = weights[begin:end], result[written:stop]
            written = stop
            displays = np.empty((count, 2, len(self.hands)), "<f4")
            arrays = (nodes, edges, starts, self.hands, boards, reach, raw, sums, displays)
            if (len(boards) != 49 or reach.size != len(starts)*len(self.hands)
                    or sums.size != reach.size or not all(a.flags.c_contiguous for a in arrays)):
                raise ValueError("bad physical frontier shape")
            rc = self.native(*game.widths, len(nodes), len(starts), len(raw), slots, slots, count,
                             *(a.ctypes.data for a in arrays), None, None, interrupt)
            if rc == 2:
                raise InterruptedError("physical turn replay cancelled")
            if rc == 3:
                raise MemoryError("physical turn replay allocation failed")
            if rc:
                raise ValueError("physical turn replay failed")
            del arrays, displays, raw
        if cursor != [split, total] or written != len(missing):
            raise ValueError("incomplete physical frontier")
        return result


def _physical_turns(db, replay, split, frontiers, budget, cancel, progress, scope):
    """Try ordered, bounded replay. Unaffordable work stays on the serial path."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor, wait
    from threading import Event
    from .policy_archive import PolicyBlocks, PolicyStudy
    tree = db._tree
    nodes, units = (scope.pending_nodes, scope.pending_units) if scope else (len(tree.group), tree.units[1])
    if (type(db) is not PolicyStudy or type(db._blocks) is not PolicyBlocks
            or db._blocks.current or tree.groups != 49 or not tree.frontier
            or nodes*sum(tree.widths)+units < _MIN_PHYSICAL_CELLS):
        return 0
    if tree is not db._blocks.tree or db._game is not db._blocks.game:
        raise ValueError("wrong physical replay identity")
    try:
        # Indexing obtains a private ctypes function wrapper. Do not
        # overwrite the Full producer's callback signature.
        native = _library()["full_policy_cancel_bank"]
    except AttributeError:
        return 0
    native.argtypes = [c_int]*8+[c_void_p]*12
    native.restype = c_int
    try:
        plan = _PhysicalTurns(db, replay, split, budget, cancel, native, scope)
    except ResourceBudgetExceeded:
        return 0
    completed = scope.completed if scope else frontiers.completed
    cores = min(os.cpu_count() or 1, getattr(os, "process_cpu_count", os.cpu_count)() or 1)
    lanes = min(6, max(1, cores//2), tree.groups-completed)
    while lanes:
        peak = plan.metadata + plan.per_task*lanes
        try:
            budget.admit(peak)
            break
        except ResourceBudgetExceeded:
            lanes -= 1
    if not lanes:
        return 0
    lane_budget = budget.less(peak-plan.per_task)
    cancelled = Event()
    pending = deque()
    next_group = completed+1
    with ThreadPoolExecutor(lanes) as pool:
        try:
            while completed < tree.groups:
                _cancel(cancel)
                while len(pending) < lanes and next_group <= tree.groups:
                    pending.append((next_group, pool.submit(plan.run, next_group, lane_budget,
                                                           cancelled.is_set)))
                    next_group += 1
                group, future = pending[0]
                while not future.done():
                    _cancel(cancel)
                    wait([future], timeout=.02)
                try:
                    sums = future.result()
                except ResourceBudgetExceeded:
                    # Headroom may shrink between turns. Keep only the
                    # authenticated prefix, retry the next turn serially.
                    break
                frontiers.commit(db, group, sums, cancel, scope.missing(group) if scope else None)
                completed = group
                frontiers.partitioned |= split or scope is not None
                if progress:
                    progress(group, tree.groups)
                pending.popleft()
                del future, sums
        finally:
            cancelled.set()
            for _, future in pending:
                future.cancel()
    return peak


def _flop(db, p, cancel, limit, frontiers=None, progress=None, cooperative=False, focus=None):
    g, t = db._game, db._tree
    width = sum(g.widths)
    frontier_bytes=len(t.frontier)*width*8
    retained=frontiers is not None and frontier_bytes<=frontiers.limit
    if cooperative and not retained:
        raise ResourceBudgetExceeded("cooperative frontier exceeds retained cache budget", "VALUE_LIMIT_FRONTIER",
                                     stage="frontier", unit="bytes", required=frontier_bytes,
                                     limit=frontiers.limit if frontiers is not None else 0)
    if retained and frontiers.stamp != archive_stamp(db):
        raise ValueError("policy frontier changed")
    scope = None
    if retained and ((focus and frontiers.completed < t.groups) or frontiers.through is not None):
        if focus and db._position(focus).index != p.index:
            raise ValueError("mismatched flop target")
        scope = _FlopSelection(db, focus or (), frontiers, cancel)
        if len(scope.wanted) == len(t.frontier) and frontiers.through is None:
            scope = None
    nodes, units = (scope.nodes, scope.units) if scope else (len(t.group), t.units[1])
    if cooperative and (nodes * width + units) * t.groups > MAX_STREAM_VISIT_CELLS:
        raise _cell_limit(nodes, units, g.widths, t.groups, "flop-total")
    cached = scope.completed if scope else frontiers.completed if retained else 0
    if scope:
        # Keep the total guard on the requested tree. Size native scratch only
        # for the maximum subset that will actually be visited in one group.
        nodes, units = scope.pending_nodes, scope.pending_units
        if progress:
            if scope.wanted:
                progress(cached, t.groups)
            else:
                progress(0, 0)
    # Each native call owns its rank rows until it returns. Keep the
    # entire conservative trunk charge except those 1,177 rows during
    # group replay, including both margins and atomic frontier scratch.
    budget = _workspace(limit)
    extra = frontier_bytes * (5 if retained else 2)
    if scope:
        # Row spans, action paths and the gathered reach for a native call.
        extra += len(t.frontier) * 1024 + frontier_bytes
    root_bytes = _admit(len(t.trunk), t.units[0], width, 1177, 1, budget,
                        widths=g.widths, stage="flop-trunk")
    root_ranks = 64 * 1177 * width
    resident = root_bytes - root_ranks + extra
    # The per-call visit guard applies to the working set of one native
    # replay. Keep the whole-tree guard above, including every physical bank.
    split = False
    estimated = 0
    if cached < t.groups:
        try:
            estimated = _admit(nodes, units, width, 49, 1 if cooperative else t.groups,
                               budget.less(resident), widths=g.widths, stage="turn-bank", group=cached+1)
        except ResourceBudgetExceeded as exc:
            if not cooperative or exc.code not in {"VALUE_LIMIT_GROUP_CELLS", "VALUE_LIMIT_WORKSPACE",
                                                   "VALUE_LIMIT_HOST"}:
                raise
            # The same bank can be computed in independent turn branches.
            # Each branch uses private scratch. Publish only a complete
            # selected set for this card, never a piece of a branch.
            split = True
            if not scope:
                resident += len(t.frontier) * 1024
    peak = resident + max(root_ranks, estimated)
    budget.admit(peak, "fixed-policy evaluation exceeds aggregate resource budget")
    _cancel(cancel)
    root = Layout(t, trunk=True)
    top = _dense(db, 0, root, cancel)
    replay = Replay(g, t, top)
    if retained and (frontiers.sums is not None or frontiers.completed):
        if frontiers.sums is None or frontiers.sums.shape != replay.sums.shape:
            raise ValueError("invalid cached policy frontier shape")
        replay.sums[:] = frontiers.sums
    if cooperative and cached < t.groups and (scope or (not p.index and not focus)):
        used = _physical_turns(db, replay, split, frontiers, budget.less(resident), cancel, progress, scope)
        peak = max(peak, resident+used)
        # A partial physical replay can fall back to serial after headroom
        # changes. Continue from the shortest *selected* prefix in that case.
        if frontiers.sums is not None:
            cached = (min(frontiers.through[j] for j in scope.wanted)
                      if scope and frontiers.through else frontiers.completed)
            replay.sums[:] = frontiers.sums
    if cached<t.groups:
        if split:
            budget.less(resident).admit(16*MIB+1, stage="turn-bank", group=cached+1)
        paths = _partition_turns(db) if split and not scope else None
        layout = None if split or scope else Layout(t)
        rows = None
        for group in range(cached+1, t.groups+1):
            _cancel(cancel)
            if scope:
                missing = scope.missing(group)
                if missing != rows:
                    layout = None
                    rows = missing
                    paths = tuple(scope.paths[j] for j in rows)
            scratch = budget.less(resident)
            if split:
                policy = None
            else:
                try:
                    scratch.admit(estimated, stage="turn-bank", group=group)
                except ResourceBudgetExceeded as exc:
                    if not cooperative or exc.code not in {"VALUE_LIMIT_WORKSPACE", "VALUE_LIMIT_HOST"}:
                        raise
                    # Host pressure can change after earlier banks committed.
                    layout = None
                    if not scope:
                        resident += len(t.frontier) * 1024
                        paths = _partition_turns(db)
                    scratch = budget.less(resident)
                    scratch.admit(16*MIB+1, stage="turn-bank", group=group)
                    split = True
                if split:
                    policy = None
                elif scope:
                    if layout is None:
                        layout = _BranchLayout(t, scope, rows, cancel)
                    policy = layout.policy(db, group, cancel)
                else:
                    policy = _dense(db, group, layout, cancel)
            if retained:
                # Replay can be cancelled during a bank; only merge private
                # completed scratch, never a partial accumulator.
                bank = replay.fork()
                if scope:
                    bank.weights = replay.weights.take(rows, axis=0)
                    bank.sums = np.zeros_like(bank.weights)
                if split:
                    used = _partitioned_bank(db, group, paths, bank, cancel, scratch)
                    peak = max(peak, resident + used)
                else:
                    bank.run(layout,group,policy,projection="summary",cancel=cancel)
                frontiers.commit(db, group, bank.sums, cancel, rows)
                frontiers.partitioned |= split
                replay.sums[:]=frontiers.sums
                del bank
            else:
                replay.run(layout,group,policy,projection="summary",cancel=cancel)
            del policy
            if progress:
                progress(group,t.groups)
        del layout
    _cancel(cancel)
    if scope and any((frontiers.through[j] if frontiers.through else frontiers.completed) != t.groups
                     for j in scope.wanted):
        raise ValueError("incomplete selected flop continuation")
    budget.less(resident).admit(root_ranks)
    values,actions=replay.run(root,0,top,projection="selected",target=p.index,cancel=cancel)
    partitioned = split or scope is not None or (retained and frontiers.partitioned)
    return values[0], actions, peak, "partitioned-bank" if partitioned else "bulk-bank"


def _local(db, p, cancel, limit, frontier_values=None, *, attribution=None, prefix=()):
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
            raise _cell_limit(len(ids), slots, g.widths, 1, "river" if len(p.board)==5 else "turn",
                              partial=bool(todo), group=p.group)
    on_river = len(p.board) == 5
    estimated = _admit(len(ids), slots, width, 1 if on_river else 49, 1, limit,
                       widths=g.widths, stage="river" if on_river else "turn", group=p.group)
    # Game has no instance DECK; preserve the worker's canonical card order.
    from cuda.worker.game import DECK
    board = sum(1 << DECK.index(card) for card in p.board)
    if on_river:
        boards = [board]
    else:
        boards = [board] + [board | (1 << c) for c in g.cards if not board & (1 << c)]
    remap = {i: j for j, i in enumerate(ids)}
    if attribution is not None:
        attribution.charge(len(ids), slots)
        tags = {p.index:attribution.initial(prefix)}
    nodes, edges = [], []

    offset = 0
    fronts = []
    for j, i in enumerate(ids):
        _cancel(cancel)
        n = db._node(i)
        card = 0 if on_river else n.card+1
        terminal = 0
        if attribution is not None:
            tag = tags.pop(i)
            if n.kind == "d":
                for choice, (move, child) in enumerate(n.edges):
                    tags[child] = attribution.after(tag, n.seat, choice, move)
            elif n.kind == "c":
                if frontier_values is None:
                    for _, child in n.edges:
                        tags[child] = tag
            else:
                terminal = attribution.label(n, tag)
        if n.kind == "c" and frontier_values is not None:
            nodes.append((ord(n.kind), n.seat, card, int(2*n.amount), len(edges), 0, len(fronts), offset))
            fronts.append(frontier_values[i])
        else:
            nodes.append((ord(n.kind), n.seat, card, int(2*n.amount), len(edges), len(n.edges), terminal, offset))
            edges.extend((move, remap[child]) for move, child in n.edges)
        if n.kind == "d":
            offset += len(n.edges) * g.widths[n.seat]
    raw = _policy_plane(db, p.group, ids, slots, cancel)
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
    native = _library()
    f = native.replay_selected_position if attribution is None else native.replay_attributed_position
    extra_types = [] if attribution is None else [c_int]*3+[c_double,c_void_p,c_void_p]
    extra_args = () if attribution is None else attribution.arguments()
    f.argtypes = [c_int]*6 + [c_void_p]*13 + extra_types
    f.restype = c_int
    frontier = np.asarray(fronts,dtype="<f8")
    centred = np.empty(width,"<f8")
    interrupt = _cancel_callback(cancel)
    status = f(*g.widths, len(ids), slots, len(boards), int(frontier_values is not None),
               *(a.ctypes.data if a is not None else None for a in
                 (nodes, edges, hands, dead, weights, paid, raw, values, None, actions, frontier, centred)),
               interrupt, *extra_args)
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


def _turn_stream(db,p,path,cancel,limit,*,attribution=None):
    from cuda.worker.game import DECK
    width=sum(db._game.widths)
    # Retain only counterfactual frontier sums, not descendant value planes.
    roots=[]
    budget = _workspace(limit)
    for item in _frontier_paths(db,path):
        budget.admit((len(roots)+1)*(width*16+512)+16*MIB+1,
                     "turn frontier exceeds resource budget", "VALUE_LIMIT_FRONTIER", stage="frontier")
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
            _,_,estimate,centred=_local(db,child,cancel,scratch,attribution=attribution,prefix=prefix)
            sums[i]+=centred
            peak=max(peak,bound+estimate)
    v,a,estimate,centred=_local(db,p,cancel,scratch,sums,attribution=attribution)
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
    from . import analysis, policy_archive, stream_reader, replay, stream_eval
    inputs = [Path(m.__file__) for m in (policy_archive, stream_reader, replay, stream_eval, reports, analysis)]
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
    def __init__(self, db, *, limit=None):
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
        # A retained prefix has one FP64 vector per chance frontier, independent
        # of the number of completed deals. Charge it only when it can fit.
        need = len(db._tree.frontier)*sum(db._game.widths)*8
        self.frontiers = FlopFrontiers(db, min(need, max(0, self.budget.limit)))

    def read(self, path, cancel=None, *, progress=None, cooperative=False, attribution=None, focused=False):
        key = (self.source, self.evaluator, self.db._key(path))
        _cancel(cancel)
        with self.lock:
            _cancel(cancel)
            if self.stamp != archive_stamp(self.db):
                raise ValueError("policy archive changed")
            if key in self.cache and attribution is None:
                self.cache.move_to_end(key)
                data = self.cache[key]
                return data, True
            p = self.db._position(key[-1])
            start_cards=len(self.db._game.board)
            budget = self.budget if attribution is None else self.budget.less(attribution.extra)
            if start_cards==4 and not p.group:
                # A direct turn's chance node only has a representative edge.
                v,a,est,_=_turn_stream(self.db,p,key[-1],cancel,budget,attribution=attribution)
                route="river-frontiers"
            elif start_cards==5 or p.group:
                try:
                    v,a,est,_=_local(self.db,p,cancel,budget,attribution=attribution)
                    route="local"
                except ResourceBudgetExceeded as exc:
                    if len(p.board)!=4 or exc.code not in {"VALUE_LIMIT_GROUP_CELLS","VALUE_LIMIT_WORKSPACE","VALUE_LIMIT_HOST"}:
                        raise
                    v,a,est,_=_turn_stream(self.db,p,key[-1],cancel,budget,attribution=attribution)
                    route="river-frontiers"
            else:
                if attribution is not None:
                    raise ValueError("attribution requires a turn or river")
                try:
                    v,a,est,route=_flop(self.db,p,cancel,self.budget,self.frontiers,progress,cooperative,
                                          key[-1] if focused else None)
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
            if key in self.cache:
                # A value-only cache cannot supply terminal parts. Retain its
                # authenticated projection without accounting for its bytes twice.
                self.cache.move_to_end(key)
                return self.cache[key], True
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


def metric_query(db, cache, path, seat=0, cancel=None, *, attribution=None):
    # Node+seat result shares cached binary metrics with the other seat.
    facade = PolicyReports(db,cache,cancel)
    metrics, hit = (cache.read(path,cancel) if attribution is None
                    else cache.read(path,cancel,attribution=attribution))
    result = reports.range_report(facade,path,seat)
    _cancel(cancel)
    _check_projection_source(db, cache)
    return dict(result, evaluation=dict(method=EVALUATOR, evaluatorSha256=cache.evaluator,
                archiveSha256=cache.source, cacheHit=hit, route=metrics.route, estimatedBytes=metrics.estimated_bytes))
